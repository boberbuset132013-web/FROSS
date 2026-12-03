from __future__ import annotations

import unittest

import torch

from fross_algorithms import (
    apply_repetition_penalty,
    build_context_parts,
    classify_runtime_error,
    clean_generated_answer,
    normalize_user_text,
    top_p_filter,
)


class FrossAlgorithmTests(unittest.TestCase):
    def test_normalize_preserves_words_and_collapses_noise(self) -> None:
        self.assertEqual(normalize_user_text("  Привет   мир\r\n\r\n\r\nТест  "), "Привет мир\n\nТест")

    def test_context_prefers_relevant_memory_and_keeps_recent_dialogue(self) -> None:
        parts = build_context_parts(
            "как настроить Python",
            [{"role": "user", "content": "Я изучаю программирование"}],
            [
                {"title": "История", "summary": "Древние события"},
                {"title": "Python", "summary": "Настройка Python и виртуального окружения"},
            ],
        )
        self.assertIn("Пользователь: Я изучаю программирование", parts)
        self.assertTrue(parts[-1].startswith("Память: Python"))

    def test_repetition_penalty_reduces_seen_token_score(self) -> None:
        logits = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0, 1.0])
        apply_repetition_penalty(logits, [4], 1.2)
        self.assertLess(float(logits[4]), 2.0)
        self.assertEqual(float(logits[5]), 1.0)

    def test_top_p_keeps_high_probability_tokens(self) -> None:
        filtered = top_p_filter(torch.tensor([5.0, 4.0, 1.0]), 0.8)
        self.assertTrue(torch.isfinite(filtered[0]))
        self.assertTrue(torch.isfinite(filtered[1]))
        self.assertFalse(torch.isfinite(filtered[2]))

    def test_cleaner_removes_runaway_duplicate_lines(self) -> None:
        self.assertEqual(clean_generated_answer("Ответ\nОтвет\nОтвет\nДальше"), "Ответ\nОтвет\nДальше")

    def test_error_categories_do_not_expose_exception_text(self) -> None:
        self.assertEqual(classify_runtime_error(ValueError("secret user input")), "invalid-input-or-config")


if __name__ == "__main__":
    unittest.main()
