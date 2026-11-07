"""每個 Agent 輸入輸出的資料格式。模型的輸出會被轉成這些格式，格式不符就會報錯。"""
from pydantic import BaseModel, Field


class Question(BaseModel):
    question: str = Field(description="要問面試者的一個問題，一次只問一件事")
    cited_chunk_ids: list[str] = Field(
        description="這個問題依據的備審資料段落 id，照原樣填寫。沒有依據就留空"
    )
    is_general: bool = Field(description="問題沒有依據任何備審資料段落時為 true")
    reason: str = Field(description="為什麼問這一題，一句話")


class Score(BaseModel):
    specificity: int = Field(description="具體程度，1 到 5 的整數")
    relevance: int = Field(description="切題程度，1 到 5 的整數")
    structure: int = Field(description="條理，1 到 5 的整數")
    reason: str = Field(description="給這些分數的理由，要指出回答中實際出現的內容")
    evidence_chunk_ids: list[str] = Field(
        description="評分時參考的備審資料段落 id，沒有參考就留空"
    )
    suggestion: str = Field(description="一句可以馬上照做的改進建議")

    def average(self) -> float:
        """總分由程式算，不讓模型自己算。"""
        return round((self.specificity + self.relevance + self.structure) / 3, 2)
