# Webpage Likability Method TODO

Deferred methods:

- Active probing / clarifying questions.
  - Trigger a second-round judgement only when agent disagreement is high or router uncertainty is high.
  - Candidate form: ask the panel or a judge model to resolve a targeted ambiguity.

- LLM Self-Assess / reflective selector.
  - Input: screenshot, 8 persona scores/reasons, and compact historical reliability summary.
  - Output: final score or trusted-agent distribution.
  - Keep deferred because it requires VLM calls and is likely less stable under the current small training split.
