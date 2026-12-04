"""Versioned prompts for multi-skill SFT demonstrations."""
STUDENT_PROMPT = r'''Solve the math problem using one useful skill from the candidates.
Start with "Selected skill: S#", then "Reason:" and one short sentence explaining applicability.
Apply the chosen skill explicitly in a concise, self-contained solution. Finish with the final answer in \boxed{} and stop. Use only one candidate skill.'''
