import argparse
import json
import random
from pathlib import Path

from tenanttune.data.format import write_jsonl

FIELDS = ["brand", "category", "colour", "gender", "occasion", "price_max", "price_min"]

HINGLISH_WORDS = [
    "sasta", "sasti", "saste", "wala", "wali", "wale", "accha", "acchi", "acche",
    "ke liye", "chahiye", "dikhao", "mein", "ka", "tak", "se kam", "se upar", "ke andar",
]

TYPO_RATE = 0.1

COLOURS = {
    "red": {"english": ["red"], "hinglish": ["laal", "lal", "red"]},
    "black": {"english": ["black"], "hinglish": ["kaal{a}", "kal{a}", "black"]},
    "white": {"english": ["white"], "hinglish": ["safed", "white"]},
    "blue": {"english": ["blue"], "hinglish": ["neel{a}", "blue"]},
    "green": {"english": ["green"], "hinglish": ["har{a}", "green"]},
    "yellow": {"english": ["yellow"], "hinglish": ["peel{a}", "yellow"]},
    "pink": {"english": ["pink"], "hinglish": ["gulabi", "pink"]},
    "brown": {"english": ["brown"], "hinglish": ["bhoor{a}", "brown"]},
    "maroon": {"english": ["maroon"], "hinglish": ["maroon"]},
    "grey": {"english": ["grey", "gray"], "hinglish": ["grey"]},
    "orange": {"english": ["orange"], "hinglish": ["orange"]},
    "purple": {"english": ["purple"], "hinglish": ["baingani", "purple"]},
}

GENDERS = {
    "men": {"english": ["men", "gents"], "hinglish": ["men", "gents"]},
    "women": {"english": ["women", "ladies"], "hinglish": ["ladies", "women"]},
    "boys": {"english": ["boys"], "hinglish": ["ladkon", "boys"]},
    "girls": {"english": ["girls"], "hinglish": ["ladkiyon", "girls"]},
}

OCCASIONS = {
    "wedding": {"english": ["wedding"], "hinglish": ["shaadi", "shadi"]},
    "festival": {"english": ["festival", "diwali"], "hinglish": ["diwali", "eid", "tyohar"]},
    "party": {"english": ["party"], "hinglish": ["party"]},
    "office": {"english": ["office"], "hinglish": ["office"]},
    "college": {"english": ["college"], "hinglish": ["college"]},
    "casual": {"english": ["casual wear", "daily wear"], "hinglish": ["daily wear", "roz pehenne"]},
    "gym": {"english": ["gym"], "hinglish": ["gym"]},
    "travel": {"english": ["travel"], "hinglish": ["travel", "ghumne"]},
}

ETHNIC_BRANDS = ["biba", "fabindia", "libas"]
CLOTHING_BRANDS = ["levis", "zara", "h&m", "allen solly"]
SPORTS_BRANDS = ["nike", "puma", "adidas"]
WATCH_BRANDS = ["titan", "fastrack", "casio"]
BAG_BRANDS = ["wildcraft", "lavie", "skybags"]

ETHNIC_OCCASIONS = ["wedding", "festival", "party"]
CLOTHING_OCCASIONS = ["office", "college", "party", "casual"]
SPORTS_OCCASIONS = ["gym", "college", "casual", "travel"]

ADULTS = ["men", "women"]
EVERYONE = ["men", "women", "boys", "girls"]

LOW_PRICES = [300, 400, 499, 500, 600, 700, 799, 800, 999, 1000, 1200, 1500, 2000]
HIGH_PRICES = [1000, 1499, 1500, 1999, 2000, 2500, 3000, 3500, 4000, 5000, 8000, 10000]

CATEGORIES = [
    {"name": "kurta", "english": ["kurta"], "hinglish": ["kurta"], "ending": "a", "brands": ETHNIC_BRANDS, "genders": ["men", "boys"], "occasions": ETHNIC_OCCASIONS, "prices": LOW_PRICES},
    {"name": "kurti", "english": ["kurti"], "hinglish": ["kurti"], "ending": "i", "brands": ETHNIC_BRANDS, "genders": ["women", "girls"], "occasions": ["office", "college", "festival"], "prices": LOW_PRICES},
    {"name": "saree", "english": ["saree", "sari"], "hinglish": ["saree", "sari"], "ending": "i", "brands": ETHNIC_BRANDS, "genders": ["women"], "occasions": ETHNIC_OCCASIONS, "prices": HIGH_PRICES},
    {"name": "lehenga", "english": ["lehenga"], "hinglish": ["lehenga"], "ending": "a", "brands": ETHNIC_BRANDS, "genders": ["women", "girls"], "occasions": ETHNIC_OCCASIONS, "prices": HIGH_PRICES},
    {"name": "sherwani", "english": ["sherwani"], "hinglish": ["sherwani"], "ending": "i", "brands": ["manyavar", "fabindia"], "genders": ["men", "boys"], "occasions": ["wedding", "festival"], "prices": HIGH_PRICES},
    {"name": "shirt", "english": ["shirt"], "hinglish": ["shirt"], "ending": "i", "brands": CLOTHING_BRANDS, "genders": EVERYONE, "occasions": CLOTHING_OCCASIONS, "prices": LOW_PRICES},
    {"name": "tshirt", "english": ["tshirt", "t-shirt"], "hinglish": ["tshirt", "t-shirt"], "ending": "i", "brands": CLOTHING_BRANDS + SPORTS_BRANDS, "genders": EVERYONE, "occasions": SPORTS_OCCASIONS, "prices": LOW_PRICES},
    {"name": "jeans", "english": ["jeans"], "hinglish": ["jeans"], "ending": "i", "brands": CLOTHING_BRANDS, "genders": EVERYONE, "occasions": ["college", "casual", "travel"], "prices": HIGH_PRICES},
    {"name": "dress", "english": ["dress"], "hinglish": ["dress"], "ending": "i", "brands": ["zara", "h&m"], "genders": ["women", "girls"], "occasions": CLOTHING_OCCASIONS, "prices": HIGH_PRICES},
    {"name": "jacket", "english": ["jacket"], "hinglish": ["jacket"], "ending": "i", "brands": CLOTHING_BRANDS + SPORTS_BRANDS, "genders": EVERYONE, "occasions": ["college", "casual", "travel"], "prices": HIGH_PRICES},
    {"name": "hoodie", "english": ["hoodie"], "hinglish": ["hoodie"], "ending": "i", "brands": ["zara", "h&m"] + SPORTS_BRANDS, "genders": EVERYONE, "occasions": SPORTS_OCCASIONS, "prices": LOW_PRICES},
    {"name": "track pants", "english": ["track pants"], "hinglish": ["track pants"], "ending": "e", "brands": SPORTS_BRANDS, "genders": EVERYONE, "occasions": SPORTS_OCCASIONS, "prices": LOW_PRICES},
    {"name": "shoes", "english": ["shoes"], "hinglish": ["shoes", "joote"], "ending": "e", "brands": SPORTS_BRANDS + ["bata"], "genders": EVERYONE, "occasions": ["office", "gym", "party", "travel"], "prices": HIGH_PRICES},
    {"name": "sandals", "english": ["sandals"], "hinglish": ["sandals"], "ending": "e", "brands": ["bata", "puma"], "genders": EVERYONE, "occasions": ["casual", "party", "travel"], "prices": LOW_PRICES},
    {"name": "heels", "english": ["heels"], "hinglish": ["heels"], "ending": "e", "brands": ["bata", "zara"], "genders": ["women"], "occasions": ["party", "wedding", "office"], "prices": HIGH_PRICES},
    {"name": "watch", "english": ["watch"], "hinglish": ["watch", "ghadi"], "ending": "i", "brands": WATCH_BRANDS, "genders": ADULTS, "occasions": ["office", "party", "wedding"], "prices": HIGH_PRICES},
    {"name": "backpack", "english": ["backpack"], "hinglish": ["backpack"], "ending": "a", "brands": ["wildcraft", "skybags", "puma"], "genders": EVERYONE, "occasions": ["college", "office", "travel"], "prices": LOW_PRICES},
    {"name": "handbag", "english": ["handbag"], "hinglish": ["handbag"], "ending": "a", "brands": BAG_BRANDS, "genders": ["women"], "occasions": ["office", "party", "casual"], "prices": HIGH_PRICES},
    {"name": "sunglasses", "english": ["sunglasses"], "hinglish": ["sunglasses"], "ending": "e", "brands": ["rayban", "fastrack"], "genders": ADULTS, "occasions": ["travel", "party", "casual"], "prices": HIGH_PRICES},
]

TEMPLATES = {
    "english": [
        "{colour} {category}",
        "{brand} {category}",
        "{colour} {category} {price}",
        "{brand} {category} {price}",
        "{category} for {gender}",
        "{category} for {gender} {price}",
        "{colour} {category} for {gender}",
        "{colour} {category} for {gender} {price}",
        "{gender} {category} {price}",
        "{brand} {colour} {category}",
        "{brand} {category} for {gender} {price}",
        "{category} for {occasion}",
        "{occasion} {category} for {gender}",
        "{colour} {category} for {occasion} {price}",
        "{brand} {category} in {colour} {price}",
        "best {category} {price}",
        "show me {colour} {category} {price}",
        "i want {brand} {category} for {occasion}",
    ],
    "hinglish": [
        "sast{a} {category}",
        "sast{a} {colour} {category} {price}",
        "{colour} {category} {price}",
        "{price} {category} dikhao",
        "{price} {colour} {category}",
        "{gender} ke liye {category}",
        "{gender} ke liye {colour} {category} {price}",
        "{gender} ke liye {brand} k{a} {category}",
        "{occasion} ke liye {category}",
        "{occasion} ke liye {colour} {category} chahiye",
        "{occasion} ke liye {category} {price}",
        "{brand} k{a} {category} {price}",
        "{brand} k{a} {colour} {category} chahiye",
        "{brand} wal{a} {category} dikhao",
        "acch{a} {category} chahiye {price}",
        "acch{a} s{a} {category} dikhao {gender} ke liye",
        "mujhe {colour} {category} chahiye {price}",
        "budget mein acch{a} {category} chahiye {occasion} ke liye",
        "koi acch{a} {category} batao {occasion} ke liye {price}",
        "{colour} wal{a} {category} {price}",
    ],
}

MAX_PHRASES = {
    "english": ["under {high}", "below {high}", "upto {high}", "less than {high}"],
    "hinglish": ["{high} tak", "{high} se kam", "{high} ke andar", "under {high}"],
}
MIN_PHRASES = {
    "english": ["above {low}", "over {low}", "more than {low}"],
    "hinglish": ["{low} se upar", "{low} se zyada"],
}
RANGE_PHRASES = {
    "english": ["{low} to {high}", "{low}-{high}", "between {low} and {high}"],
    "hinglish": ["{low} se {high}", "{low} se {high} tak", "{low} se {high} ke beech"],
}


def write_price(price: int, style: str) -> str:
    if style == "k" and price >= 1000 and price % 500 == 0:
        return f"{price / 1000:g}k"
    if style == "symbol":
        return f"₹{price}"
    if style == "rs":
        return f"rs {price}"
    return str(price)


def make_price(rng: random.Random, language: str, prices: list[int]) -> tuple[str, int | None, int | None]:
    kind = rng.choice(["max", "max", "max", "range", "range", "min"])
    style = rng.choice(["plain", "plain", "k", "symbol", "rs"])
    middle = len(prices) // 2
    low, high = rng.choice(prices), rng.choice(prices)
    if kind == "max":
        low = None
        phrase = rng.choice(MAX_PHRASES[language]).replace("{high}", write_price(high, style))
    elif kind == "min":
        high = None
        phrase = rng.choice(MIN_PHRASES[language]).replace("{low}", write_price(low, style))
    else:
        low, high = rng.choice(prices[:middle]), rng.choice(prices[middle:])
        phrase = rng.choice(RANGE_PHRASES[language])
        phrase = phrase.replace("{low}", write_price(low, style)).replace("{high}", write_price(high, style))
    return phrase, low, high


def add_typo(rng: random.Random, text: str) -> str:
    words = text.split(" ")
    long_words = [i for i, word in enumerate(words) if word.isalpha() and len(word) >= 5]
    if not long_words:
        return text
    i = rng.choice(long_words)
    word = words[i]
    pos = rng.randrange(1, len(word) - 1)
    if rng.random() < 0.5:
        words[i] = word[:pos] + word[pos + 1:]
    else:
        words[i] = word[:pos] + word[pos] + word[pos:]
    return " ".join(words)


def make_row(rng: random.Random) -> dict:
    language = rng.choice(["english", "hinglish"])
    category = rng.choice(CATEGORIES)
    query = rng.choice(TEMPLATES[language])
    answer = dict.fromkeys(FIELDS)

    answer["category"] = category["name"]
    query = query.replace("{category}", rng.choice(category[language]))

    if "{brand}" in query:
        answer["brand"] = rng.choice(category["brands"])
        query = query.replace("{brand}", answer["brand"])
    if "{colour}" in query:
        answer["colour"] = rng.choice(list(COLOURS))
        query = query.replace("{colour}", rng.choice(COLOURS[answer["colour"]][language]))
    if "{gender}" in query:
        answer["gender"] = rng.choice(category["genders"])
        query = query.replace("{gender}", rng.choice(GENDERS[answer["gender"]][language]))
    if "{occasion}" in query:
        answer["occasion"] = rng.choice(category["occasions"])
        query = query.replace("{occasion}", rng.choice(OCCASIONS[answer["occasion"]][language]))
    if "{price}" in query:
        phrase, answer["price_min"], answer["price_max"] = make_price(rng, language, category["prices"])
        query = query.replace("{price}", phrase)

    query = query.replace("{a}", category["ending"])
    if rng.random() < TYPO_RATE:
        query = add_typo(rng, query)
    return {"input": query, "output": json.dumps(answer, sort_keys=True, ensure_ascii=False)}


def generate(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_row(rng) for _ in range(n)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = generate(3000, seed=1)
    train_inputs = {row["input"] for row in train}
    test = [row for row in generate(600, seed=2) if row["input"] not in train_inputs][:500]
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "test.jsonl", test)
    print(f"train: {len(train)}, test: {len(test)}")


if __name__ == "__main__":
    main()
