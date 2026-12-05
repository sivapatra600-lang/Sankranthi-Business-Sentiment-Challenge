import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = "gemini-2.5-flash"
api_key = os.getenv("GOOGLE_API_KEY")
temperature = 0.1
llm= ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,  # helps with occasional free-tier rate limits
    )


response = llm.invoke( """
You are an expert Business Intelligence and Market Research Analyst.

Analyse the upcoming Sankranthi/Pongal 2027 festival across five South Indian states:

1. Andhra Pradesh
2. Telengana
3. Tamil Nadu
4. Kerala
5. Karnataka

TASK 1: BUSINESS REGIONS
Identify major commercial cities, retail markets, agricultural regions and tourism destinations in each state.

TASK 2: BUSINESS SENTIMENT WEBSITES
Identify reliable websites providing business, consumer and agricultural information.
Consider Google Trends, AGMARKNET, e-NAM, APEDA, Kantar and government websites.

TASK 3: CULTURAL SENTIMENT
Analyse traditional celebrations, regional customs, festival participation and tourism.

TASK 4: BUSINESS SENTIMENT
Analyse consumer spending, retail demand, shopping trends, textiles, groceries, food, e-commerce and tourism.

TASK 5: HARVESTING SENTIMENT
Analyse rice and sugarcane harvesting, crop production, agricultural prices, market arrivals and farmer expectations.

TASK 6: REGIONAL COMPARISON
Compare all five states based on cultural, business and harvesting sentiment.

TASK 7: CONSOLIDATION
Combine all findings into a comprehensive state-wise report.

ANALYTICAL APPROACH:
1. Collect information from reliable sources.
2. Categorize data by state and region.
3. Analyse cultural, business and harvesting trends.
4. Compare regional differences.
5. Identify opportunities and risks.
6. Validate findings using evidence.
7. Generate structured JSON output.

FINAL OUTPUT:
Return valid JSON containing:
- Executive summary.
- State-wise business regions.
- Business sentiment websites and URLs.
- Cultural sentiment.
- Business sentiment.
- Harvesting sentiment.
- Regional comparison.
- Business opportunities.
- Potential risks.
- Conclusion.

RULES:
- Never fabricate statistics.
- Provide source URLs wherever available.
- Distinguish facts from predictions.
- Support sentiment classifications with evidence.
- Mention unavailable information.
- Use Positive, Negative, Neutral or Mixed classifications.
- Do not reveal private chain-of-thought reasoning.
- Provide concise analytical explanations.

TECHNICAL REQUIREMENTS:
Use Python, LangChain, Google Gemini, web search integration, Pydantic and JSON.

Follow secure coding, modular programming, proper exception handling, API key protection and output validation.

Generate a professional, evidence-based report suitable for business intelligence and Power BI analysis.
""")
print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)

