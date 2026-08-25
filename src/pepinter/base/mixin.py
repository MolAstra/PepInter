import torch
from abc import ABC, abstractmethod
from typing import Any, List
import torch.nn.functional as F

from pepinter.esmc.configuration_esmc import ESMCConfig
# from pepinter.esmc.modeling_esmc import ESMCForCLIP
from pepinter.pepinter import ESMSeqTokenizer


class GenMixin(ABC):
    @abstractmethod
    def forward(self, inputs: Any, **kwargs) -> Any:
        """模型前向计算，子类必须实现"""
        raise NotImplementedError

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        """把 token id 序列转成字符串，子类必须实现"""
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        """把文本转成 token id 序列，子类必须实现"""
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
        max_length: int = 20,
        do_sample: bool = True,
        top_k: int = 50,
        temperature: float = 1.0,
        **kwargs,
    ) -> str:
        """核心生成逻辑"""
        input_ids = self.encode(prompt)
        generated = list(input_ids)

        for _ in range(max_length):
            logits = self.forward(generated, **kwargs)

            # 取最后一个 token 的分布
            next_token_logits = logits[-1]

            if do_sample:
                # Top-k 采样
                next_token = self._sample_top_k(
                    next_token_logits, top_k=top_k, temperature=temperature
                )
            else:
                # 贪心解码
                next_token = int(next_token_logits.argmax())

            generated.append(next_token)

            # 停止条件：假设 token=0 是 <eos>
            if next_token == 0:
                break

        return self.decode(generated)

    def _sample_top_k(self, logits, top_k=50, temperature=1.0):
        logits = torch.tensor(logits) / temperature
        values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)))
        probs = F.softmax(values, dim=-1)
        idx = torch.multinomial(probs, num_samples=1).item()
        return indices[idx].item()
