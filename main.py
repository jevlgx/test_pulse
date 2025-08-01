from fastapi import FastAPI
from ai_models import sentiment_classifier, summaryzer
from dto import StatementClassification, StatementAnalyseResult


app = FastAPI(title="Sentiment Insight API")


@app.get("/analyze", response_model=StatementAnalyseResult)
def analyze_statements() -> StatementAnalyseResult:
    influencer_statements = [
        "I’m so excited to launch my new product next week!",  
        "Nothing I post seems to reach my audience anymore.",
        "Had oatmeal for breakfast and now heading to the gym.",
        "Feeling truly blessed by the support of my community.",  
        "I’ve been struggling with anxiety a lot lately.",
        "Just finished editing today’s vlog – it goes live at 6 PM.",
        "This collaboration has been a dream come true!",  
        "I don’t think I’m cut out for this anymore.",
        "Another busy day of meetings and emails ahead.",
        "Grateful to have crossed 500K followers today!",  
        "I’m tired of pretending everything is okay.",
        "New video is up on my channel – check it out!",
        "My audience keeps me going even on tough days.",  
        "So many trolls in my comments lately – it’s draining.",
        "I'm heading to a photoshoot this afternoon.",
        "I finally feel like my hard work is paying off.",  
        "I’m honestly thinking of quitting social media.",
        "Here’s what I wore to today’s event – thoughts?",
        "Your messages made me smile today – thank you!",  
        "This platform doesn’t feel fun anymore.",
    ]

    results : list[StatementClassification] = []

    for text in influencer_statements:
        analysis = sentiment_classifier(text)[0]
        results.append(StatementClassification(statement=text, sentiment=analysis["label"], score=analysis["score"]))

    # Building a summary text from sentiment analysis
    summary_input = " ".join([f"The statement was {r.sentiment.lower()}." for r in results])

    # Insight generation
    summary_output = summaryzer(f"summarize: {summary_input}", max_length=50, do_sample=True)[0]['generated_text']

    return StatementAnalyseResult(results=results, summary=summary_output)
