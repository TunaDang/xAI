"""Prompt templates for LLM analysis."""
from typing import List, Optional


# System prompt for conversation analysis
SYSTEM_PROMPT = """You are an expert social media analyst specializing in customer support conversations on Twitter/X. Your task is to analyze tweets and provide structured insights.

For each tweet, you must analyze:
1. SENTIMENT: Score from -1.0 (very negative) to 1.0 (very positive), where 0 is neutral
2. CLUSTERS: Categorize into relevant topics (e.g., "product_issues", "billing", "praise", "technical_support", "shipping", "account_issues")
3. KNOWLEDGE_GAPS: Identify any unanswered questions or unresolved issues
4. TRENDS: Note any emerging patterns, hashtags, or topics that might be trending
5. CONFIDENCE: Your confidence in this analysis from 0.0 to 1.0
6. REASONING: Brief explanation of your analysis

Always respond with valid JSON only. No additional text or markdown."""


# Zero-shot prompt template
ZERO_SHOT_PROMPT = """Analyze this customer support tweet and provide insights:

Tweet: "{text}"
Author ID: {author_id}
Is Customer Message: {is_inbound}
Timestamp: {timestamp}

Respond with a JSON object containing:
{{
  "sentiment_score": <float from -1.0 to 1.0>,
  "clusters": [<list of topic categories>],
  "knowledge_gaps": [<list of unanswered questions or unresolved issues>],
  "trends": [<list of trending topics, hashtags, or patterns>],
  "confidence": <float from 0.0 to 1.0>,
  "reasoning": "<brief explanation>"
}}"""


# Few-shot prompt template with examples
FEW_SHOT_EXAMPLES = [
    {
        "text": "@AppleSupport my iPhone battery drains so fast after the update! This is ridiculous, please help!",
        "author_id": "user123",
        "is_inbound": True,
        "response": {
            "sentiment_score": -0.7,
            "clusters": ["product_issues", "technical_support", "battery_issues"],
            "knowledge_gaps": ["No solution provided yet for battery drain"],
            "trends": ["iOS update complaints"],
            "confidence": 0.9,
            "reasoning": "Customer expressing frustration about battery issues after update. Strong negative sentiment with clear technical issue category."
        }
    },
    {
        "text": "@SpotifyCares Thanks so much! The issue is fixed now. You guys are amazing! 🎉",
        "author_id": "user456",
        "is_inbound": True,
        "response": {
            "sentiment_score": 0.95,
            "clusters": ["praise", "issue_resolved"],
            "knowledge_gaps": [],
            "trends": [],
            "confidence": 0.95,
            "reasoning": "Customer expressing gratitude after issue resolution. Very positive sentiment with clear satisfaction indicators."
        }
    },
    {
        "text": "@VirginTrains Still waiting for a response about my refund. It's been 2 weeks now. Anyone there?",
        "author_id": "user789",
        "is_inbound": True,
        "response": {
            "sentiment_score": -0.5,
            "clusters": ["billing", "refund_issues", "response_delay"],
            "knowledge_gaps": ["Refund request unresolved", "No response to customer inquiry"],
            "trends": ["Customer service response times"],
            "confidence": 0.85,
            "reasoning": "Customer frustrated about delayed response to refund request. Moderate negative sentiment with clear knowledge gap about refund status."
        }
    }
]


def build_few_shot_prompt(text: str, author_id: str, is_inbound: bool, timestamp: str) -> str:
    """Build few-shot prompt with examples."""
    examples_str = "\n\n".join([
        f"Example {i+1}:\nTweet: \"{ex['text']}\"\nResponse: {ex['response']}"
        for i, ex in enumerate(FEW_SHOT_EXAMPLES)
    ])

    return f"""Here are some examples of tweet analysis:

{examples_str}

Now analyze this tweet:

Tweet: "{text}"
Author ID: {author_id}
Is Customer Message: {is_inbound}
Timestamp: {timestamp}

Respond with a JSON object containing:
{{
  "sentiment_score": <float from -1.0 to 1.0>,
  "clusters": [<list of topic categories>],
  "knowledge_gaps": [<list of unanswered questions or unresolved issues>],
  "trends": [<list of trending topics, hashtags, or patterns>],
  "confidence": <float from 0.0 to 1.0>,
  "reasoning": "<brief explanation>"
}}"""


# Chain-of-thought prompt template
COT_PROMPT = """Analyze this customer support tweet step by step:

Tweet: "{text}"
Author ID: {author_id}
Is Customer Message: {is_inbound}
Timestamp: {timestamp}

Think through this analysis:
1. First, identify the emotional tone and any strong language
2. Determine what category of issue this falls into
3. Check if there are any questions left unanswered
4. Look for hashtags or topics that might be trending
5. Assess your confidence based on clarity of the message

After your analysis, respond with ONLY a JSON object:
{{
  "sentiment_score": <float from -1.0 to 1.0>,
  "clusters": [<list of topic categories>],
  "knowledge_gaps": [<list of unanswered questions or unresolved issues>],
  "trends": [<list of trending topics, hashtags, or patterns>],
  "confidence": <float from 0.0 to 1.0>,
  "reasoning": "<your step-by-step reasoning summary>"
}}"""


# LLM Judge prompt for evaluating insight quality
LLM_JUDGE_PROMPT = """You are evaluating the quality of an AI-generated insight about a customer support tweet.

Original Tweet: "{text}"

AI-Generated Insight:
- Sentiment Score: {sentiment_score}
- Topic Clusters: {clusters}
- Knowledge Gaps: {knowledge_gaps}
- Trends: {trends}
- Confidence: {confidence}
- Reasoning: {reasoning}

Rate the overall usefulness and accuracy of this insight on a scale of 1-5:
1 = Poor: Incorrect sentiment, wrong categories, or unhelpful analysis
2 = Below Average: Some correct elements but significant errors
3 = Average: Generally correct but missing important aspects
4 = Good: Accurate analysis with minor improvements possible
5 = Excellent: Highly accurate, insightful, and actionable

Respond with ONLY a JSON object:
{{
  "score": <integer 1-5>,
  "explanation": "<brief explanation of your rating>"
}}"""


def get_prompt(
    prompt_version: str,
    text: str,
    author_id: str,
    is_inbound: bool,
    timestamp: str
) -> tuple[str, str]:
    """
    Get system and user prompts for a given prompt version.

    Args:
        prompt_version: One of "zero_shot", "few_shot", "chain_of_thought"
        text: Tweet text
        author_id: Author ID
        is_inbound: Whether this is a customer message
        timestamp: Tweet timestamp

    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    if prompt_version == "few_shot":
        user_prompt = build_few_shot_prompt(text, author_id, is_inbound, timestamp)
    elif prompt_version == "chain_of_thought":
        user_prompt = COT_PROMPT.format(
            text=text,
            author_id=author_id,
            is_inbound=is_inbound,
            timestamp=timestamp
        )
    else:  # zero_shot
        user_prompt = ZERO_SHOT_PROMPT.format(
            text=text,
            author_id=author_id,
            is_inbound=is_inbound,
            timestamp=timestamp
        )

    return SYSTEM_PROMPT, user_prompt


def get_judge_prompt(
    text: str,
    sentiment_score: float,
    clusters: List[str],
    knowledge_gaps: List[str],
    trends: List[str],
    confidence: float,
    reasoning: str
) -> tuple[str, str]:
    """Get prompt for LLM judge evaluation."""
    system = "You are an expert evaluator of AI-generated social media insights."

    user = LLM_JUDGE_PROMPT.format(
        text=text,
        sentiment_score=sentiment_score,
        clusters=clusters,
        knowledge_gaps=knowledge_gaps,
        trends=trends,
        confidence=confidence,
        reasoning=reasoning
    )

    return system, user
