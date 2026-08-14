"""Tests for the zero_copy_json port.

Run with: python -m unittest test_zero_copy_json -v
"""

from __future__ import annotations

import unittest

from zero_copy_json import JsonError, parse


class ScalarTests(unittest.TestCase):
    def test_null(self) -> None:
        self.assertIsNone(parse("null"))

    def test_booleans(self) -> None:
        self.assertIs(parse("true"), True)
        self.assertIs(parse("false"), False)

    def test_integer(self) -> None:
        self.assertEqual(parse("42"), 42.0)

    def test_negative_and_fraction(self) -> None:
        self.assertEqual(parse("-3.5"), -3.5)

    def test_exponent(self) -> None:
        self.assertEqual(parse("1.5e3"), 1500.0)
        self.assertEqual(parse("2E-2"), 0.02)

    def test_leading_zero_accepted_like_the_rust_original(self) -> None:
        # Documented scope note in the original: not a fully spec
        # validating parser, accepts a leading zero.
        self.assertEqual(parse("01"), 1.0)

    def test_plain_string(self) -> None:
        self.assertEqual(parse('"hello"'), "hello")


class EscapeTests(unittest.TestCase):
    def test_basic_escapes(self) -> None:
        self.assertEqual(parse(r'"a\nb\tc\"d"'), 'a\nb\tc"d')

    def test_unicode_escape(self) -> None:
        self.assertEqual(parse(r'"A"'), "A")

    def test_surrogate_pair(self) -> None:
        # U+1D11E (MUSICAL SYMBOL G CLEF) as a UTF-16 surrogate pair.
        self.assertEqual(parse(r'"𝄞"'), "\U0001D11E")

    def test_unpaired_high_surrogate_is_an_error(self) -> None:
        with self.assertRaises(JsonError):
            parse(r'"\uD834"')

    def test_multibyte_passthrough(self) -> None:
        self.assertEqual(parse('"café \\n done"'), "café \n done")


class CompositeTests(unittest.TestCase):
    def test_array(self) -> None:
        self.assertEqual(parse("[1, 2, 3]"), [1.0, 2.0, 3.0])

    def test_empty_array_and_object(self) -> None:
        self.assertEqual(parse("[]"), [])
        self.assertEqual(parse("{}"), {})

    def test_object_preserves_key_order(self) -> None:
        result = parse('{"z": 1, "a": 2, "m": 3}')
        self.assertEqual(list(result.keys()), ["z", "a", "m"])

    def test_nested_structure(self) -> None:
        doc = '{"name": "test", "values": [1, 2, {"nested": true}], "extra": null}'
        result = parse(doc)
        self.assertEqual(
            result,
            {"name": "test", "values": [1.0, 2.0, {"nested": True}], "extra": None},
        )


class ErrorTests(unittest.TestCase):
    def test_unterminated_string(self) -> None:
        with self.assertRaises(JsonError):
            parse('"unterminated')

    def test_trailing_garbage(self) -> None:
        with self.assertRaises(JsonError):
            parse("123 456")

    def test_missing_colon(self) -> None:
        with self.assertRaises(JsonError):
            parse('{"a" 1}')

    def test_trailing_comma_in_array_is_rejected(self) -> None:
        with self.assertRaises(JsonError):
            parse("[1, 2,]")

    def test_error_reports_byte_offset(self) -> None:
        try:
            parse("[1, 2, x]")
        except JsonError as e:
            self.assertEqual(e.pos, 7)
        else:
            self.fail("expected JsonError")


if __name__ == "__main__":
    unittest.main()
