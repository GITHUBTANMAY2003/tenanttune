from tenanttune.templates import build_messages


def test_build_messages_classify():
    m = build_messages("classify", {"labels": ["a", "b"]}, "hello")
    assert m[0]["content"] == "Classify the user's text into exactly one of these labels:\na, b\nReply with the label only."
    assert m[1] == {"role": "user", "content": "hello"}


def test_build_messages_json_with_instructions():
    cfg = {"fields": ["colour", "brand"], "instructions": "Prices are in rupees."}
    m = build_messages("json_extract", cfg, "red kurta")
    assert m == [
        {
            "role": "system",
            "content": "Extract these fields from the user's text: colour, brand. Reply with only a JSON object with exactly these keys. Use null for any field that is not mentioned.\nPrices are in rupees.",
        },
        {"role": "user", "content": "red kurta"},
    ]
