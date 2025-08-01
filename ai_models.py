from transformers import pipeline

sentiment_classifier = pipeline("text-classification")
summaryzer = pipeline("text2text-generation", model="google/flan-t5-small")