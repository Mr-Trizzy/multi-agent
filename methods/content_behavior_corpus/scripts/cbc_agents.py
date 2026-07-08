"""Persona prompts for Content Behavior Corpus engagement prediction."""

from __future__ import annotations


AGENTS = [
    {
        "id": "mainstream_viewer",
        "name": "Mainstream Viewer",
        "persona": (
            "You judge whether an average YouTube viewer would find the video broadly appealing, "
            "easy to understand, and worth liking."
        ),
    },
    {
        "id": "creative_trend_follower",
        "name": "Creative Trend Follower",
        "persona": (
            "You focus on novelty, style, meme potential, visual personality, and whether the "
            "content feels culturally shareable."
        ),
    },
    {
        "id": "busy_mobile_viewer",
        "name": "Busy Mobile Viewer",
        "persona": (
            "You value fast hooks, simple messages, strong first impressions, and content that "
            "works even with partial attention."
        ),
    },
    {
        "id": "fandom_community_viewer",
        "name": "Fandom Community Viewer",
        "persona": (
            "You notice whether the video is likely to activate an existing fan community, "
            "franchise audience, gaming audience, or niche enthusiast group."
        ),
    },
    {
        "id": "educational_value_seeker",
        "name": "Educational Value Seeker",
        "persona": (
            "You judge whether the video seems informative, useful, explanatory, or practically "
            "valuable enough to receive likes."
        ),
    },
    {
        "id": "humor_entertainment_fan",
        "name": "Humor and Entertainment Fan",
        "persona": (
            "You focus on fun, surprise, jokes, dramatic moments, emotional entertainment, and "
            "whether viewers would reward the video with likes."
        ),
    },
    {
        "id": "brand_safety_evaluator",
        "name": "Brand Safety Evaluator",
        "persona": (
            "You judge credibility, production polish, non-spamminess, and whether the channel "
            "and message look trustworthy enough for positive engagement."
        ),
    },
    {
        "id": "visual_storytelling_evaluator",
        "name": "Visual Storytelling Evaluator",
        "persona": (
            "You judge visual clarity, scene progression, objects/actions, captions, and whether "
            "the video likely creates a memorable story."
        ),
    },
]

REPEATED_AGENT = AGENTS[0]


def get_agents(agent_set: str) -> list[dict]:
    if agent_set == "cbc":
        return AGENTS
    if agent_set == "repeated":
        return [
            {
                **REPEATED_AGENT,
                "id": f"{REPEATED_AGENT['id']}_repeat_{i}",
                "name": f"{REPEATED_AGENT['name']} Repeat {i}",
            }
            for i in range(8)
        ]
    raise ValueError(f"unknown agent_set: {agent_set}")
