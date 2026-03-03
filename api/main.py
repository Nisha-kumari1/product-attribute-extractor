from fastapi import FastAPI
from pydantic import BaseModel
from src.extractor import extract_attributes

app = FastAPI(title="Product Attribute Extraction API")


class DescriptionInput(BaseModel):
    description: str


@app.post("/extract")
def extract(data: DescriptionInput):
    attributes = extract_attributes(data.description)
    return attributes