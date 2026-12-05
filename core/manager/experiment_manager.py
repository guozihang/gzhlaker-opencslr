import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import faulthandler
import time
from collections import OrderedDict
faulthandler.enable()
import torch
import torch.nn as nn
from .log_manager import LogManager
from .dataloader_manager import DataloaderManager
from .module_manager import ModuleManager
from .device_manager import DeviceManager
from pipeline.single import seq_train, seq_eval
from models import Keys
from utils.runtime_control import RuntimeControl
from utils.checkpoint_compat import describe_diff, describe_ignorable, partition_key_diff
from utils.seed_utils import set_seed, get_rng_state, set_rng_state

class ExperimentManager:
    """实验管理器。

    管理完整的实验生命周期，包括模型初始化、训练、评估、测试、推理，
    以及模型权重的保存与加载、断点续训等功能。
    """
    # 类变量
    arg = None
    rng = None
    device = None
    dataset = {}
    data_loader = {}
    gloss_dict = None
    model = None
    optimizer = None
    kernel_sizes = None
    
    @classmethod
    def init(cls, arg):
        """初始化实验管理器。

        依次执行随机种子初始化、模型模块初始化、模型权重加载。

        Args:
            arg: 命令行参数对象
        """
        cls.arg = arg
        cls.init_seed()
        cls.init_module()
        cls.load()

    @classmethod
    def init_seed( cls ):
        """初始化随机种子。

        如果配置了 random_fix，则固定 Torch、NumPy、Python 内置随机数
        生成器的种子，确保实验结果可复现。DDP 下各 rank 使用不同但确定的种子。

        注意 set_seed 内部按 seed + rank 派生实际种子，所以这里传基础 seed。
        """
        if not cls.arg.random_fix:
            return
        set_seed(cls.arg.random_seed, DeviceManager.rank, deterministic=True)

    @classmethod
    def save_rng_state(cls):
        """保存当前随机数生成器状态，供断点续训恢复随机数序列。

        Returns:
            dict: 包含 torch / cuda / numpy / python 状态的字典
        """
        return get_rng_state()

    @classmethod
    def set_rng_state(cls, rng_dict):
        """恢复随机数生成器状态（断点续训用）。

        Args:
            rng_dict: 由 save_rng_state 产出的状态字典
        """
        set_rng_state(rng_dict)

    @classmethod
    def init_module( cls ):
        """初始化模型、优化器和学习率调度器。

        从 ModuleManager 中获取已构建的模型、优化器和调度器实例。
        """
        cls.model = ModuleManager.get("model")
        cls.optimizer = ModuleManager.get("optimizer")
        cls.scheduler = ModuleManager.get("scheduler")

    @classmethod
    def run( cls ):
        """运行实验。

        根据 phase 参数决定执行训练或测试流程。
        """
        if cls.arg.phase == 'train':
            cls.run_train()
        elif cls.arg.phase == 'test':
            cls.run_test()
        else:
            raise ValueError(f"Unsupported phase: {cls.arg.phase!r}. Expected 'train' or 'test'.")

    @classmethod
    def run_train( cls ):
        """执行训练流程。

        按 epoch 循环执行训练和评估，保存最佳模型和定期检查点，
        记录训练时间、验证集和测试集的 WER 指标。

        若通过 ``--control-file`` 启用了运行时控制面，则每个 epoch 边界轮询一次
        控制文件，并把控制对象传入 ``seq_train`` 以在 batch 循环内周期性轮询。
        epoch 循环使用 while 形式，每次重新读取 ``num_epoch``，从而支持训练中途
        延长或提前停止。
        """
        best_dev = 100.0
        best_epoch = 0
        total_time = 0
        seq_model_list = [ ]
        control = RuntimeControl(getattr(cls.arg, "control_file", None))
        control.bind(arg=cls.arg, optimizer=cls.optimizer,
                     scheduler=cls.scheduler, model=cls.model)
        epoch = cls.arg.optimizer_args [ 'start_epoch' ]
        while epoch < cls.arg.num_epoch :
            # epoch 边界轮询: 先应用改动,再计算 save_model/eval_model,使区间变更当个 epoch 即生效
            overrides = control.poll(epoch=epoch)
            if overrides is not None and DeviceManager.is_main_process ( ) :
                LogManager.info (
                    '运行时控制 revision {} 已处理: applied={}, ignored={}'.format (
                        control.last_revision,
                        control.last_applied,
                        control.last_ignored ) )
            save_model = epoch % cls.arg.save_interval == 0
            eval_model = epoch % cls.arg.eval_interval == 0
            epoch_time = time.time ( )
            dev_wer = best_dev
            DataloaderManager.set_epoch('train', epoch)
            seq_train (
                DataloaderManager.DATALOADER['train'],
                cls.model ,
                cls.optimizer ,
                cls.scheduler,
                cls.device ,
                epoch ,
                loss_weights = cls.arg.loss_weights ,
                control = control
            )
            if eval_model:
                # 确保所有进程同步进入评估阶段，避免非主进程提前开始下一 epoch
                DeviceManager.barrier()
                if DeviceManager.is_main_process():
                    dev_wer = seq_eval(
                        cls.arg,
                        DataloaderManager.DATALOADER['dev'],
                        cls.model,
                        cls.device,
                        'dev',
                        epoch,
                        cls.arg.work_dir
                    )
                    # 只有刷新 best 的 epoch 才写权威 test 结果,
                    # 保证 experiment_result.json 对应留存的 _best_model.pt
                    test_wer = seq_eval(
                        cls.arg,
                        DataloaderManager.DATALOADER['test'],
                        cls.model,
                        cls.device,
                        'test',
                        epoch,
                        cls.arg.work_dir,
                        authoritative=dev_wer < best_dev
                    )
                    LogManager.info({"Dev": dev_wer})
                    LogManager.info({"Test": test_wer})
                DeviceManager.barrier()
            if dev_wer < best_dev :
                best_dev = dev_wer
                best_epoch = epoch
                model_path = "{}_best_model.pt".format ( cls.arg.work_dir )
                cls.save_model ( epoch , model_path )
                if DeviceManager.is_main_process ( ) :
                    LogManager.info ( 'Save best model' )
            if DeviceManager.is_main_process ( ) :
                LogManager.info ( 'Best_dev: {:05.2f}, Epoch : {}'.format ( best_dev , best_epoch ) )
            if save_model:
                model_path = "{}dev_{:05.2f}_epoch{}_model.pt".format(cls.arg.work_dir, dev_wer, epoch)
                seq_model_list.append(model_path)
                cls.save_model(epoch, model_path)
            # 每个 epoch 结束后同步所有进程，避免非主进程提前进入下一 epoch
            DeviceManager.barrier()
            epoch_time = time.time() - epoch_time
            total_time += epoch_time
            if DeviceManager.is_main_process ( ) :
                LogManager.info ('Epoch {} costs {} mins {} seconds'.format ( epoch , int ( epoch_time ) // 60 ,
                                                                               int ( epoch_time ) % 60 ) )
            epoch += 1
        DeviceManager.barrier()
        if DeviceManager.is_main_process ( ) :
            LogManager.info ( 'Training costs {} hours {} mins {} seconds'.format ( int ( total_time ) // 60 // 60 ,
                                                                                    int ( total_time ) // 60 % 60 ,
                                                                                    int ( total_time ) % 60 ) )

    @classmethod
    def run_test( cls ):
        """执行测试流程。

        在验证集和测试集上评估模型，输出 WER 指标。
        """
        dev_wer = seq_eval ( cls.arg , DataloaderManager.DATALOADER [ "dev" ] , cls.model , cls.device ,
                             "dev" , 6667 , cls.arg.work_dir)
        test_wer = seq_eval ( cls.arg , DataloaderManager.DATALOADER [ "test" ] , cls.model , cls.device ,
                              "test" , 6667 , cls.arg.work_dir)
        DeviceManager.barrier()
        if DeviceManager.is_main_process ( ) :
            LogManager.info ( 'Dev WER: {:05.2f}\n'.format ( dev_wer ) )
            LogManager.info ( 'Test WER: {:05.2f}\n'.format ( test_wer ) )
            LogManager.info ( 'Evaluation Done.\n' )

    @classmethod
    def run_inference(cls, video_data, video_length):
        """执行单次推理。

        对输入视频数据进行前向推理，返回识别结果。
        推理时填充 dummy label，loss 结果直接丢弃。

        Args:
            video_data: 视频帧数据张量
            video_length: 视频帧长度张量

        Returns:
            list: 识别结果句子列表
        """
        cls.model.eval()
        data = {
            Keys.VID: DeviceManager.to(video_data),
            Keys.VID_LGT: DeviceManager.to(video_length),
            # forward 固定执行 loss 容器,推理时填充 dummy label,loss 结果直接丢弃
            Keys.LABEL: torch.zeros(1, 1, dtype=torch.long),
            Keys.LABEL_LGT: torch.tensor([1], dtype=torch.long),
        }
        with torch.no_grad():
            ret_dict = cls.model(data)
        return ret_dict[Keys.RECOGNIZED_SENTS]

    @classmethod
    def load(cls):
        """加载模型权重。

        根据配置加载预训练权重或检查点权重，然后将模型迁移到指定设备。
        """
        if cls.arg.load_weights:
            cls.load_model_weights(cls.model, cls.arg.load_weights)
        elif cls.arg.load_checkpoints:
            cls.load_checkpoint_weights(cls.model, cls.optimizer)
        cls.model = cls.model_to_device(cls.model)

    @classmethod
    def model_to_device(cls, model):
        """将模型迁移到指定设备并包装 DDP。

        Args:
            model: 待迁移的模型实例

        Returns:
            nn.Module: 迁移并可能包装后的模型
        """
        model = model.to(DeviceManager.output_device)
        if DeviceManager.is_distributed:
            # 多机多卡场景下使用 PyTorch 原生 SyncBatchNorm，实现跨进程 BN 统计量同步。
            if DeviceManager.output_device.type == "cuda":
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
                LogManager.info("Converted BatchNorm to SyncBatchNorm for DDP training.")
            model = nn.parallel.DistributedDataParallel(
                model,
                device_ids=[DeviceManager.local_rank] if DeviceManager.output_device.type == "cuda" else None,
                output_device=DeviceManager.local_rank if DeviceManager.output_device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        elif len(DeviceManager.gpu_list) > 1:
            model = nn.DataParallel(
                model,
                device_ids=DeviceManager.gpu_list,
                output_device=0,
            )
        return model

    @classmethod
    def save_model ( cls , epoch , save_path ) :
        """保存模型检查点（仅 rank 0）。

        保存当前 epoch、模型状态字典、优化器状态、调度器状态和随机数生成器状态。

        Args:
            epoch: 当前训练轮数
            save_path: 模型保存路径
        """
        if not DeviceManager.is_main_process():
            return
        model_state = cls.model.module.state_dict() if hasattr(cls.model, 'module') else cls.model.state_dict()
        torch.save ( {
            'epoch' : epoch ,
            'model_state_dict' : model_state ,
            'optimizer_state_dict' : cls.optimizer.state_dict ( ) ,
            'scheduler_state_dict' : cls.scheduler.state_dict ( ) ,
            'rng_state' : cls.save_rng_state ( ) ,
        } , save_path )

    @classmethod
    def load_model_weights(cls, model, weight_path):
        """加载预训练模型权重。

        从指定路径加载模型权重，可选择忽略某些权重层。

        加载不是「全有或全无」:先用 ``strict=False`` 取回差异,再由
        ``utils.checkpoint_compat`` 判定。只有**可证明不影响前向**的键
        (SlowFast 的别名键、从不使用的外层 fc、BatchNorm 计数器)才放行并记日志,
        其余任何缺失/多余一律报错 —— 既能让上游发布的权重与本仓库旧权重都直接
        加载,又不会把真正的结构不匹配悄悄咽下去。

        Args:
            model: 模型实例
            weight_path: 权重文件路径

        Raises:
            RuntimeError: 存在无法解释的 key 差异时抛出。
        """
        state_dict = torch.load(weight_path, map_location=DeviceManager.output_device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        if len(cls.arg.ignore_weights):
            for w in cls.arg.ignore_weights:
                if state_dict.pop(w, None) is not None:
                    LogManager.info('Successfully Remove Weights: {}.'.format(w))
                else:
                    LogManager.info('Can Not Remove Weights: {}.'.format(w))
        weights = cls.modified_weights(state_dict)
        model_to_load = model.module if hasattr(model, 'module') else model
        missing, unexpected = model_to_load.load_state_dict(weights, strict=False)
        report = partition_key_diff(missing, unexpected)
        if report["fatal_missing"] or report["fatal_unexpected"]:
            raise RuntimeError(
                "权重与模型结构不匹配,拒绝加载: {}\n"
                "排查提示:SlowFast 的融合方式要与权重一致——默认 SLOWFAST_64x2_R101_50_50.yaml"
                "(FuseFastToSlow) 对应上游与本仓库重构前的权重,"
                "04ede88..9bd3e00 期间(默认 FuseBiAdd)训的权重改用 "
                "SLOWFAST_64x2_R101_50_50_FuseBiAdd.yaml;"
                "SEN 的时序卷积用 model_args.temporal_conv 选择(maxpool=上游结构)。".format(
                    describe_diff(report)
                )
            )
        if report["ignorable_missing"] or report["ignorable_unexpected"]:
            LogManager.info(
                '权重与模型有可忽略差异({}),已按上游/本地兼容方式加载: {}'.format(
                    describe_ignorable(report), describe_diff(report) or '无致命差异'
                )
            )

    @staticmethod
    def modified_weights(state_dict):
        """移除权重键名中 DDP/DataParallel 添加的 'module.' 前缀。

        Args:
            state_dict: 原始状态字典

        Returns:
            OrderedDict: 键名归一后的状态字典
        """
        return OrderedDict([
            (k.replace('module.', ''), v) for k, v in state_dict.items()
        ])

    @classmethod
    def load_checkpoint_weights(cls, model, optimizer):
        """加载检查点权重以恢复训练（断点续训）。

        加载模型权重、随机数生成器状态、优化器状态、调度器状态，
        并设置恢复训练的起始 epoch。

        Args:
            model: 模型实例
            optimizer: 优化器实例
        """
        cls.load_model_weights(model, cls.arg.load_checkpoints)
        state_dict = torch.load(cls.arg.load_checkpoints, map_location=DeviceManager.output_device)
        rng_cuda = state_dict.get('rng_state', {}).get('cuda')
        if rng_cuda is not None and torch.cuda.is_available() and len(torch.cuda.get_rng_state_all()) == len(rng_cuda):
            LogManager.info("Loading random seeds...")
            cls.set_rng_state(state_dict['rng_state'])
        if "optimizer_state_dict" in state_dict.keys():
            LogManager.info("Loading optimizer parameters...")
            cls.optimizer.load_state_dict(state_dict["optimizer_state_dict"])
        if "scheduler_state_dict" in state_dict.keys():
            LogManager.info("Loading scheduler parameters...")
            cls.scheduler.load_state_dict(state_dict["scheduler_state_dict"])
        cls.arg.optimizer_args['start_epoch'] = state_dict["epoch"] + 1
        LogManager.info(f"Resuming from checkpoint: epoch {cls.arg.optimizer_args['start_epoch']}")
