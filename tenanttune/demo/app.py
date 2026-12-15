import json
import secrets
from dataclasses import dataclass, field
from textwrap import shorten

import httpx

from tenanttune import config
from tenanttune.registry import Registry

GATEWAY_URL = "http://localhost:9000"
REQUEST_TIMEOUT = 60
N_EXAMPLES = 3
LABEL_LENGTH = 120
USER = "demo"
METRICS = {"classify": "accuracy", "json_extract": "exact match"}

BASE_NOT_RUN = (
    "Not run for typed questions. For security, a client can never choose the model: live requests always go"
    " through this company's adapter. Base answers exist only for saved test examples, recorded during evaluation."
)
NO_LABEL = (
    "No correct answer to compare: your text is not from the test set, so it has no label."
    " Judge the adapter's answer yourself."
)
MATCHES = "Matches the adapter answer recorded in evaluation"
GATEWAY_DOWN = "The gateway did not answer, try again"
TEXT_LENGTH = f"Type between 1 and {config.MAX_INPUT_CHARS} characters"


@dataclass(frozen=True)
class Company:
    tenant_id: str
    name: str
    key: str = field(repr=False)
    scores: str
    examples: list[dict]


@dataclass(frozen=True)
class Answer:
    base: str = ""
    live: str = ""
    correct: str = ""
    match: str = ""
    status: str = ""


def load_companies() -> dict[str, Company]:
    keys_path = config.home() / "demo_keys.json"
    if not keys_path.is_file():
        raise ValueError(f"no demo keys found at {keys_path}")
    registry = Registry(config.registry_path())
    companies = {}
    for tenant_id, key in sorted(json.loads(keys_path.read_text(encoding="utf-8")).items()):
        tenant = registry.get_by_api_key(key)
        if tenant is None or tenant.tenant_id != tenant_id:
            raise ValueError(f"the demo key of {tenant_id} does not belong to it")
        if tenant.status != "ready":
            continue
        eval_path = config.results_dir() / f"eval_{tenant_id}.json"
        if not eval_path.is_file():
            raise ValueError(f"no evaluation found at {eval_path}")
        saved = json.loads(eval_path.read_text(encoding="utf-8"))
        base, adapter = saved["base"], saved["adapter"]
        scores = (
            f"Full test set ({adapter['n']} examples), {METRICS[tenant.task_type]}: "
            f"base model {base['primary']:.1%}, company adapter {adapter['primary']:.1%}"
        )
        companies[tenant.name] = Company(tenant_id, tenant.name, key, scores, saved["samples"][:N_EXAMPLES])
    if not companies:
        raise ValueError("no company is ready")
    return companies


def call_gateway(client: httpx.Client, key: str, body: dict) -> tuple[int, dict]:
    response = client.post(f"{GATEWAY_URL}/v1/predict", json=body, headers={"Authorization": f"Bearer {key}"})
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {}


def answer(client: httpx.Client, company: Company, text: str) -> Answer:
    if not text.strip() or len(text) > config.MAX_INPUT_CHARS:
        return Answer(status=TEXT_LENGTH)
    example = next((example for example in company.examples if example["input"] == text), None)
    base = example["base_pred"] if example else BASE_NOT_RUN
    correct = example["gold"] if example else NO_LABEL
    try:
        code, reply = call_gateway(client, company.key, {"input": text})
    except httpx.HTTPError:
        return Answer(base=base, correct=correct, status=GATEWAY_DOWN)
    if code != 200 or "output" not in reply:
        reason = f": {reply['detail']}" if isinstance(reply.get("detail"), str) else ""
        return Answer(base=base, correct=correct, status=f"Request failed ({code}){reason}")
    live = reply["output"]
    match = ""
    if example:
        recorded = example["adapter_pred"]
        match = MATCHES if live == recorded else f"Differs from evaluation, which recorded: {recorded}"
    return Answer(base, live, correct, match, f"Answered in {reply['latency_ms']:.0f} ms")


def show_attempt(client: httpx.Client, sent: str, key: str, body: dict) -> str:
    try:
        code, reply = call_gateway(client, key, body)
    except httpx.HTTPError:
        return GATEWAY_DOWN
    verdict = f"Rejected with {code}" if code in (401, 422) else f"NOT REJECTED, the gateway returned {code}"
    return f"Sent: {sent}\n{json.dumps(body)}\n\n{verdict}\n{json.dumps(reply, indent=2)}"


def try_wrong_key(client: httpx.Client, company: Company) -> str:
    return show_attempt(client, "a made-up key", "tt_wrong", {"input": company.examples[0]["input"]})


def try_other_company(client: httpx.Client, company: Company, other: Company) -> str:
    body = {"input": company.examples[0]["input"], "tenant_id": other.tenant_id}
    return show_attempt(client, f"{company.name}'s key, asking for {other.name}", company.key, body)


def example_choices(company: Company) -> list[tuple[str, int]]:
    return [
        (shorten(example["input"], LABEL_LENGTH, placeholder=" ..."), number)
        for number, example in enumerate(company.examples)
    ]


def build_page(companies: dict[str, Company], client: httpx.Client):
    import gradio as gr

    names = list(companies)
    first, last = companies[names[0]], companies[names[-1]]
    empty = [""] * 5

    def change_company(name: str):
        company = companies[name]
        return company.scores, gr.Radio(choices=example_choices(company), value=None), "", *empty

    def choose_example(name: str, number: int):
        return companies[name].examples[number]["input"], *empty

    def ask(name: str, text: str):
        result = answer(client, companies[name], text)
        return result.base, result.live, result.correct, result.match, result.status

    with gr.Blocks(title="TenantTune", analytics_enabled=False) as page:
        gr.Markdown("# TenantTune\nOne base model, one adapter per company")
        with gr.Tab("Ask a company"):
            company = gr.Dropdown(names, value=first.name, label="Company")
            scores = gr.Markdown(first.scores)
            examples = gr.Radio(example_choices(first), label="Saved examples from the test set")
            text = gr.Textbox(label="Text", lines=3, max_length=config.MAX_INPUT_CHARS)
            button = gr.Button("Ask", variant="primary")
            with gr.Row():
                base = gr.Textbox(label="Base model (recorded in evaluation)", lines=4)
                live = gr.Textbox(label="Company adapter (live, through the gateway)", lines=4)
                correct = gr.Textbox(label="Correct answer", lines=4)
            match = gr.Textbox(label="Live answer compared with evaluation")
            status = gr.Textbox(label="Status")
        with gr.Tab("Tenant isolation"):
            gr.Markdown("Each button sends a real request to the gateway and shows its reply.")
            wrong_key = gr.Button("Use a wrong key")
            other_company = gr.Button(f"Use {first.name}'s key but ask for {last.name}")
            attempt = gr.Textbox(label="Gateway reply", lines=16)

        results = [base, live, correct, match, status]
        private = {"api_visibility": "private"}
        company.input(change_company, company, [scores, examples, text, *results], **private)
        examples.input(choose_example, [company, examples], [text, *results], **private)
        button.click(ask, [company, text], results, **private)
        wrong_key.click(lambda: try_wrong_key(client, first), None, attempt, **private)
        other_company.click(lambda: try_other_company(client, first, last), None, attempt, **private)
    return page


def run_page(page) -> None:
    password = secrets.token_urlsafe(12)
    _, _, share_url = page.launch(
        share=True, auth=(USER, password), prevent_thread_lock=True, quiet=True, footer_links=[]
    )
    if not share_url:
        page.close()
        raise SystemExit("Gradio could not create a share link, run the demo again")
    print(f"link: {share_url}\nusername: {USER}\npassword: {password}", flush=True)
    page.block_thread()


def main():
    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        try:
            client.get(f"{GATEWAY_URL}/health").raise_for_status()
            page = build_page(load_companies(), client)
        except httpx.HTTPError:
            raise SystemExit("the gateway is not running, start it first")
        except ValueError as error:
            raise SystemExit(f"demo setup failed: {error}")
        run_page(page)


if __name__ == "__main__":
    main()
