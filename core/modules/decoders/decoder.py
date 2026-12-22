"""Decoder module for converting model outputs to text sequences.

Provides greedy max decoding and CTC beam search decoding for
converting sequence logits into recognized gloss sequences.
"""

import torch
from libs.ctcdecode import CTCBeamDecoder
from itertools import groupby
from models import Keys, require


class Decoder(object):
    """CTC decoder, and the `decoder` slot of the four-container contract.

    Use ``decode()`` directly to decode a batch of logits, or call the instance
    on a data dict to run as the pipeline's decoder stage: it reads
    ``SEQUENCE_LOGITS`` and ``FEAT_LEN``, and writes ``RECOGNIZED_SENTS`` back.

    Args:
        args: Config dict containing "num_classes" and optionally "decode_mode"
            ("max" for greedy, anything else for beam search; default "beam").
        gloss_dict: Dictionary mapping gloss indices to (gloss_string, ...) tuples.
        blank_id: Index of the CTC blank token (default 0).
    """

    def __init__(self, args, gloss_dict, blank_id=0):
        num_classes = args["num_classes"]
        self.i2g_dict = dict((v[0], k) for k, v in gloss_dict.items())
        self.search_mode = args.get("decode_mode", "beam")
        self.blank_id = blank_id
        self.beam_width = int(args.get("beam_width", 10))
        if self.beam_width <= 0:
            raise ValueError(
                "beam_width 必须为正整数,收到 {!r}".format(self.beam_width))
        vocab = [chr(x) for x in range(20000, 20000 + num_classes)]
        self.ctc_decoder = CTCBeamDecoder(
            vocab, beam_width=self.beam_width, blank_id=blank_id,
            num_processes=10)

    def __call__(self, data):
        """Decode model output from the data dict.

        Reads sequence logits and feature lengths, performs beam search decoding,
        and stores recognized sentences in the data dict.

        Args:
            data: Data dict containing Keys.SEQUENCE_LOGITS and Keys.FEAT_LEN.

        Returns:
            dict: Contains Keys.RECOGNIZED_SENTS with decoded gloss sequences.
        """
        require(data, Keys.SEQUENCE_LOGITS, Keys.FEAT_LEN, who="Decoder")
        pred = self.decode(data[Keys.SEQUENCE_LOGITS], data[Keys.FEAT_LEN],
                           batch_first=False, probs=False)
        return {
            Keys.RECOGNIZED_SENTS: pred
        }

    def decode(self, nn_output, vid_lgt, batch_first=True, probs=False):
        """Decode model output into gloss sequences.

        Args:
            nn_output: Network output logits, shape (B, T, N) or (T, B, N).
            vid_lgt: Actual lengths of each sequence.
            batch_first: Whether batch dimension is first.
            probs: If True, nn_output is already probabilities.

        Returns:
            list: List of decoded sequences, each as [(gloss, idx), ...].
        """
        if not batch_first:
            nn_output = nn_output.permute(1, 0, 2)
        if self.search_mode == "max":
            return self.MaxDecode(nn_output, vid_lgt)
        else:
            return self.BeamSearch(nn_output, vid_lgt, probs)

    def BeamSearch(self, nn_output, vid_lgt, probs=False):
        """CTC beam search decoding.

        Uses the built-in libs.ctcdecode CTCBeamDecoder (pure Python port) for beam search decoding.

        CTCBeamDecoder shapes:
            Input:  nn_output (B, T, N), should be passed through a softmax layer
            Output: beam_results (B, N_beams, T), int, decoded by i2g_dict
                    beam_scores (B, N_beams), p=1/np.exp(beam_score)
                    timesteps (B, N_beams)
                    out_lens (B, N_beams)

        Args:
            nn_output: Network output, shape (B, T, N).
            vid_lgt: Actual lengths of each sequence.
            probs: If True, nn_output is already probabilities.

        Returns:
            list: Decoded sequences with gloss labels and indices.
        """
        if not probs:
            nn_output = nn_output.softmax(-1).cpu()
        vid_lgt = vid_lgt.cpu()
        beam_result, beam_scores, timesteps, out_seq_len = self.ctc_decoder.decode(nn_output, vid_lgt)
        ret_list = []
        for batch_idx in range(len(nn_output)):
            first_result = beam_result[batch_idx][0][:out_seq_len[batch_idx][0]]
            # 折叠被 blank 隔开的重复 token(A blank A 应输出单个 A),
            # 否则解码结果会多出大量重复 gloss,拉高 WER
            if len(first_result) != 0:
                first_result = torch.stack([x[0] for x in groupby(first_result)])
            ret_list.append([(self.i2g_dict[int(gloss_id)], idx) for idx, gloss_id in
                             enumerate(first_result)])
        return ret_list

    def MaxDecode(self, nn_output, vid_lgt):
        """Greedy max decoding with CTC collapse.

        Takes argmax over vocabulary at each timestep, then collapses
        repeated labels and removes blank tokens.

        Args:
            nn_output: Network output, shape (B, T, N).
            vid_lgt: Actual lengths of each sequence.

        Returns:
            list: Decoded sequences with gloss labels and indices.
        """
        index_list = torch.argmax(nn_output, axis=2)
        vid_lgt = vid_lgt.cpu()
        batchsize, lgt = index_list.shape
        ret_list = []
        for batch_idx in range(batchsize):
            group_result = [x[0] for x in groupby(index_list[batch_idx][:int(vid_lgt[batch_idx])])]
            filtered = [*filter(lambda x: x != self.blank_id, group_result)]
            # 去掉 blank 后,A blank A 会变成相邻的两个 A,需要再折叠一次
            if len(filtered) > 0:
                max_result = torch.stack(filtered)
                max_result = [x[0] for x in groupby(max_result)]
            else:
                max_result = filtered
            ret_list.append([(self.i2g_dict[int(gloss_id)], idx) for idx, gloss_id in
                             enumerate(max_result)])
        return ret_list
