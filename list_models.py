"""列出 fastembed 支援的嵌入模型，挑一個中文或多語的填進 kb.py 的 EMBED_MODEL。"""
from fastembed import TextEmbedding

for m in TextEmbedding.list_supported_models():
    print(m.get("model"), "| 維度", m.get("dim"), "| 大小(GB)", m.get("size_in_GB"))
