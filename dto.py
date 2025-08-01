from pydantic import BaseModel
from typing import List, Dict


# output schema for one sentence classification
class StatementClassification(BaseModel):
    statement: str
    sentiment: str
    score: float

# General output schema
class StatementAnalyseResult(BaseModel):
    results: List[StatementClassification]
    summary: str