"""Redact secret-looking values from file content before it is sent to an LLM.

DockSec's AI pass sends Dockerfile / compose file content to the configured
LLM provider. Files under analysis frequently contain the very credentials
DockSec is meant to flag, so by default the values (never the keys) of
secret-looking assignments are masked before the content leaves the machine.
The key names stay visible, which is all the model needs to flag an exposed
credential; the secret material itself is replaced with a marker.

Disable with --no-redact (e.g. when scanning files known to hold only dummy
values and full-fidelity analysis is preferred).
"""

import re
from bisect import bisect_left, bisect_right
from typing import List, Tuple

REDACTED = "[REDACTED-BY-DOCKSEC]"

# Key names that suggest the assigned value is a secret. Used fail-closed by
# redaction through is_redactable_env_key (substring match). Detection uses
# is_secret_env_key, which matches whole segments so quantity knobs such as
# MAX_TOKENS are not credentials.
_SECRET_KEY = re.compile(
    r"(password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|"
    r"private[_-]?key|credential|auth|"
    # DB_PASS and KEY_PASSPHRASE, but not BYPASS, COMPASS or PASSENGER_APP_ENV.
    r"(?<![a-z])pass(?:phrase|code)?(?![a-z]))",
    re.IGNORECASE,
)

# Roots that mark a credential. Matched as a whole segment after splitting on
# _ and -, and as a prefix or suffix of a segment so concatenated names like
# GITHUBTOKEN and DBPASSWORD still match.
_SECRET_ROOTS = (
    "password", "passwd", "pwd",
    "secret",
    "token",
    "apikey",
    "credential",
    "auth",
)

_SECRET_PLURALS = frozenset({
    "passwords", "passwds", "pwds",
    "secrets",
    "credentials",
})

_SECRET_SEGMENT_PAIRS = frozenset({
    ("api", "key"), ("api", "keys"),
    ("access", "key"), ("access", "keys"),
    ("private", "key"), ("private", "keys"),
    ("auth", "key"), ("auth", "keys"),
    ("tokenizer", "key"), ("tokenizer", "keys"),
})

# Concatenated pair spellings (APIKEY, ACCESSKEYS) that do not split on _.
_SECRET_CONCAT_PAIRS = frozenset({
    "apikey", "apikeys",
    "accesskey", "accesskeys",
    "privatekey", "privatekeys",
    "authkey", "authkeys",
})

# Short forms of password. Matched as a whole last word of the name only, so
# DB_PASS and DB_PASS2 count, and COMPASS, BYPASS and PASS_THROUGH do not.
_SHORT_PASSWORD_WORDS = frozenset({"pass", "passphrase", "passcode"})

# Common non-secret names that contain "auth" as a substring.
_AUTHOR_WORDS = frozenset({"author", "authors"})

# Exact names that are quantity knobs, TTL settings, or other known
# non-credentials. Arbitrary prefixes are not accepted; only the documented
# vendor prefixes in _NONSECRET_PREFIXES may be prepended. Generic prefixes
# such as app, model, and llm are excluded so APP_TOKENS_PER_MINUTE,
# MODEL_MAX_TOKENS and LLM_API_TOKEN still match as secrets.
_NONSECRET_EXACT = frozenset({
    "max_tokens", "min_tokens", "num_tokens", "n_tokens",
    "token_limit", "token_count", "token_budget",
    "tokens_per_second", "tokens_per_min", "tokens_per_minute",
    "tokens_per_hour", "tokens_per_request",
    "max_output_tokens", "max_input_tokens", "max_completion_tokens",
    "max_new_tokens", "max_total_tokens",
    "max_batch_prefill_tokens", "max_batch_total_tokens",
    "min_output_tokens", "min_input_tokens",
    "max_tokens_per_request", "max_tokens_per_minute", "max_tokens_per_second",
    "context_tokens", "completion_tokens",
    "input_tokens", "output_tokens", "total_tokens",
    "tokenizers_parallelism",
    "token_ttl", "access_token_ttl",
    "access_token_expire_minutes", "access_token_expire_seconds",
    "tokenizer_cache",
    "postgres_host_auth_method",
})

_NONSECRET_PREFIXES = frozenset({
    "openai", "anthropic", "azure", "huggingface", "hf",
    "gpt", "claude", "gemini",
})

# Suffixes marking a variable that holds a path to a secret rather than the
# secret itself. POSTGRES_PASSWORD_FILE=/run/secrets/db_password is the Docker
# secrets pattern. Applied to detection only; redaction stays fail-closed.
_SECRET_INDIRECTION_SUFFIXES = ("_file", "_path", "_filepath")

# Switches of the official MySQL and MariaDB images. Their value is "yes" or "1":
# it asks for a generated or expiring root password and is not one itself.
PASSWORD_SWITCHES = frozenset({
    "mysql_random_root_password",
    "mariadb_random_root_password",
    "mysql_onetime_password",
})

# nginx directives that templates read from the environment. Their value is the
# address of a backend.
_PROXY_DIRECTIVES = frozenset({
    "proxy_pass", "fastcgi_pass", "uwsgi_pass", "scgi_pass", "grpc_pass",
})


def _segments(key: str) -> list:
    return [part for part in re.split(r"[_-]+", key) if part]


def _segment_is_credential(part: str) -> bool:
    """True when one name segment looks like a credential word."""
    if part in _SECRET_PLURALS or part in _SECRET_CONCAT_PAIRS:
        return True
    for plural in _SECRET_PLURALS:
        if len(part) > len(plural) and (
            part.startswith(plural) or part.endswith(plural)
        ):
            return True
    for root in _SECRET_ROOTS:
        if root == "auth":
            if part in _AUTHOR_WORDS:
                continue
            if part == "auth" or "oauth" in part:
                return True
            if part.startswith("auth") or part.endswith("auth"):
                return True
            continue
        if root == "token":
            if part.startswith("tokenizer") or part.startswith("tokenize"):
                continue
            if part in ("token", "tokens"):
                return True
            if (
                part.startswith("token")
                or part.endswith("token")
                or part.endswith("tokens")
            ):
                return True
            continue
        if part == root:
            return True
        if len(part) > len(root) and (
            part.startswith(root) or part.endswith(root)
        ):
            return True
    return False


def _pair_segments(parts: list) -> list:
    """Segments for pair lookup, with trailing digits stripped.

    ``API_KEY1`` is then the same pair as ``API_KEY``. A segment that is only
    digits (``API_KEY_1``) is left unchanged so the ``(api, key)`` pair still
    sits on adjacent segments.
    """
    return [re.sub(r"\d+$", "", part) or part for part in parts]


def _has_secret_segment_pair(parts: list) -> bool:
    """True when two adjacent segments form a known credential pair."""
    normalized = _pair_segments(parts)
    return any(pair in _SECRET_SEGMENT_PAIRS for pair in zip(normalized, normalized[1:]))


def _ends_with_short_password(parts: list) -> bool:
    """True when the last word is PASS or similar: ``DB_PASS``, ``DB_PASS_1``."""
    words = [part for part in _pair_segments(parts) if not part.isdigit()]
    return bool(words) and words[-1] in _SHORT_PASSWORD_WORDS


def _has_credential_segment(key: str) -> bool:
    parts = _segments(key)
    if not parts:
        return False
    if _has_secret_segment_pair(parts):
        return True
    if _ends_with_short_password(parts):
        return True
    return any(_segment_is_credential(part) for part in parts)


def _matches_token_knob_name(key_norm: str) -> bool:
    """True when the name is an allowlisted knob, optionally with a known prefix.

    Exact names and ``*_HOST_AUTH_METHOD`` match on their own. A prefix is
    accepted only when it is in ``_NONSECRET_PREFIXES`` and the remainder is
    an exact allowlisted name, so ``OPENAI_MAX_TOKENS`` is a knob while
    ``APP_TOKENS_PER_MINUTE``, ``MODEL_MAX_TOKENS``, ``FOO_TOKENS_PER_BAR``
    and ``PROMPT_TOKENS`` are not.
    """
    if key_norm in _NONSECRET_EXACT:
        return True
    if key_norm == "host_auth_method" or key_norm.endswith("_host_auth_method"):
        return True
    for name in _NONSECRET_EXACT:
        suffix = "_" + name
        if key_norm.endswith(suffix) and key_norm[:-len(suffix)] in _NONSECRET_PREFIXES:
            return True
    return False


def _is_nonsecret_token_knob(key: str) -> bool:
    """True for an allowlisted quantity knob or known non-credential name.

    Exact allowlist hits are taken as written. A known prefix such as
    ``OPENAI_MAX_TOKENS`` is a knob only when no other segment is a
    credential word, so ``SECRET_MAX_TOKENS`` stays a secret.
    """
    key_norm = str(key).lower().replace("-", "_")
    if key_norm in _NONSECRET_EXACT:
        return True
    if key_norm == "host_auth_method" or key_norm.endswith("_host_auth_method"):
        return True
    if not _matches_token_knob_name(key_norm):
        return False
    parts = _segments(key_norm)
    if not parts:
        return False
    if _has_secret_segment_pair(parts):
        return False
    for part in parts:
        if part in ("token", "tokens") or part.startswith("tokenizer"):
            continue
        if _segment_is_credential(part):
            return False
    return True


def is_secret_env_key(key: str) -> bool:
    """True when an environment variable name looks like it holds a secret.

    Hints match as whole segments and as prefixes/suffixes of a segment, so
    ``API_TOKEN``, ``GITHUBTOKEN`` and ``CREDENTIALS`` are secrets while
    ``MAX_TOKENS`` and ``TOKENIZERS_PARALLELISM`` are not. ``OAUTH_CLIENT``
    and ``BASICAUTH`` still match; ``AUTHOR`` and ``POSTGRES_HOST_AUTH_METHOD``
    do not. ``PASS``, ``PASSPHRASE`` and ``PASSCODE`` count only as the last
    word, as in ``DB_PASS``. Names ending in ``_FILE`` / ``_PATH`` hold a path to a secret,
    not the secret, and are excluded from detection (redaction still masks
    their values). Official-image switches such as
    ``MYSQL_RANDOM_ROOT_PASSWORD`` are also excluded: their value is not a
    password.
    """
    key_norm = str(key).lower().replace("-", "_")
    if key_norm.endswith(_SECRET_INDIRECTION_SUFFIXES):
        return False
    if key_norm in PASSWORD_SWITCHES or key_norm in _PROXY_DIRECTIVES:
        return False
    if _is_nonsecret_token_knob(key):
        return False
    return _has_credential_segment(key_norm)


def is_redactable_env_key(key: str) -> bool:
    """Fail-closed: True when a value assigned to this key should be masked.

    Broader than :func:`is_secret_env_key`: substring matching (the original
    redaction regex) and no ``_FILE`` / ``_PATH`` exemption. Token-quantity
    knobs such as ``MAX_TOKENS`` are still masked; they are excluded only
    from scoring and finding detection. :func:`redact_content` uses this
    check on every assignment path (Dockerfile ``ENV``/``ARG``, Compose
    list items, and YAML mappings).
    """
    return _SECRET_KEY.search(str(key)) is not None


# Values that look like secret material regardless of the key name.
_SECRET_VALUE_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"ghp_[A-Za-z0-9]{36,}"),  # GitHub personal access token
    re.compile(r"gho_[A-Za-z0-9]{36,}"),  # GitHub OAuth token
    re.compile(r"github_pat_[A-Za-z0-9_]{22,}"),  # GitHub fine-grained PAT
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack token
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),  # OpenAI-style API key
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"),  # JWT
]

_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)

# Credentials embedded in a URL userinfo: scheme://user:password@host. Common in
# DB and broker URLs (DATABASE_URL, REDIS_URL, AMQP_URL, MONGO_URI, ...) whose
# key names do not look secret, so the password would otherwise slip through
# both the key-based and the value-shaped checks. Only the password is masked;
# the scheme, user, and host stay visible so the model can still flag it.
_URL_CREDENTIALS = re.compile(
    r"(?P<prefix>[a-zA-Z][a-zA-Z0-9+.-]*://[^:@/\s]*:)(?P<pw>[^@/\s]+)(?P<at>@)"
)

# A complete YAML quoted string, with \" or '' for a quote inside it.
_QUOTED = r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*')"""

# KEY=value pairs (Dockerfile ENV/ARG, compose list-style environment, .env
# lines). Values may be quoted (including escaped quotes); interpolations like
# ${VAR} are left alone.
_ASSIGN_EQ = re.compile(
    rf"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)=(?P<val>{_QUOTED}|[^\s]+)"
)

# YAML mapping style: KEY: value (compose dict-style environment). The key may
# be quoted. In YAML, a "#" starts a comment only after whitespace and outside
# quotes. If the quotes do not add up, the rest of the line is the value.
_ASSIGN_COLON = re.compile(
    rf"^(?P<lead>\s*-?\s*)(?P<quote>[\"']?)(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)"
    r"(?P=quote)(?P<sep>\s*:\s+)"
    rf"(?:(?P<val>{_QUOTED}|[^\s\"'#].*?)(?P<comment>\s+#.*)?\s*|(?P<rest>[\"'].*))$"
)

# Compose list item: quoted or unquoted KEY=value.
_ASSIGN_LIST_ITEM = re.compile(
    rf"^(?P<lead>\s*-\s+)(?=(?P<item>{_QUOTED}|[\w.-]+={_QUOTED}|[^\s\"'].*?)(?P<comment>\s+#.*)?\s*$)"
    r"(?P<quote>[\"']?)(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)="
)

# Whitespace between two words of a command, which can continue on the next line.
_GAP = r"(?:[ \t]|\\[ \t]*\r?\n)+"

# Dockerfile space form: ENV KEY value. The value is the rest of the instruction.
_ENV_SPACE = re.compile(
    rf"^(?P<lead>[ \t]*(?:ENV|ARG){_GAP}(?P<key>[A-Za-z_][A-Za-z0-9_.-]*){_GAP})"
    r"(?P<val>(?:[^=\s\\]|\\(?![ \t]*\r?\n))(?:\\[ \t]*\r?\n|[^\n])*)",
    re.IGNORECASE | re.MULTILINE,
)

# One shell word, which can hold quoted parts. \" is a quote inside a JSON string.
# If a word starts with a quote that is not closed, it is the rest of the line.
_WORD = (
    r"""(?:(?:\\"(?:(?!\\")[^\n])*\\"|"(?:[^"\\\n]|\\.)*"|'[^'\n]*'|\$\([^)\n]*\)"""
    r"""|\\[^\s"]|[^\s"'\\;&|])+|\\?["'][^\n]*)"""
)

# An option that takes a secret: --password, --db-password, --token, -storepass.
# The secret word must end the name, so --password-stdin and --token-file do not
# match. --no-auth, --ask-password and --disabled-password take no value.
_SECRET_OPTION = (
    r"(?<![\w-])--?(?!-|(?:no|ask|disabled)-)[\w.-]*"
    rf"(?:pass|passphrase|secret[_-]?key|{_SECRET_KEY.pattern})"
)
# "docker build --secret id=name" names a secret and does not hold it.
_OPTION_VALUE = re.compile(
    rf"(?P<lead>{_SECRET_OPTION}{_GAP})(?![-;&|<>#)]|id=|type=)(?P<val>{_WORD})", re.IGNORECASE
)

# The same in an exec-form list: ["app", "--password", "hunter2"]
_OPTION_EXEC = re.compile(
    rf"(?P<lead>(?P<quote>[\"']){_SECRET_OPTION}(?P=quote)[\s\\]*,[\s\\]*(?P=quote))"
    r"(?!-)(?P<val>(?:(?!(?P=quote))[^\\\n]|\\.)*)(?=(?P=quote))",
    re.IGNORECASE,
)

# The same in a YAML block list where option and value are separate items:
#   - --requirepass
#   - hunter2
# A subsequent long flag (--other) is skipped as a separate option, while
# single-dash values (e.g. a password starting with "-") are still redacted.
# If a value starts with an unclosed quote or has trailing text after quotes,
# the fallback treats the rest of the line as the value (matching _WORD).
_OPTION_YAML_LIST = re.compile(
    r"^(?P<lead>(?P<indent>[ \t]*)-\s+(?P<opt_q>[\"']?)"
    rf"{_SECRET_OPTION}(?P=opt_q)(?:[ \t]+#[^\r\n]*)?[ \t]*\r?\n"
    r"(?P=indent)-\s+)"
    r"(?![\"']?--)"
    rf"(?:(?P<val>{_QUOTED}|[^\s\"'#][^\r\n]*?)(?P<end>(?:[ \t]+#[^\r\n]*)?[ \t]*)"
    r"|(?P<rest>[\"'][^\r\n]*))(?P<cr>\r?)$",
    re.IGNORECASE | re.MULTILINE,
)

# -p and -u hold a secret only in some commands, so these match the command up to
# its end: a separator outside quotes, or the end of the last continued line.
_COMMAND_REST = (
    r"""(?:"(?:[^"\\\n]|\\.)*"|'[^'\n]*'|\\[ \t]*\r?\n|\\.|[^"'\\\n;&|])*"""
)
_LOGIN_COMMAND = re.compile(rf"(?<![\w-])login(?![\w-]){_COMMAND_REST}")
_LOGIN_PASSWORD = re.compile(rf"(?P<lead>(?<!\S)-p{_GAP})(?P<val>{_WORD})")
_CURL_COMMAND = re.compile(rf"(?<![\w-])curl(?![\w-]){_COMMAND_REST}")
_CURL_USER = re.compile(
    rf"(?P<lead>(?<!\S)(?:-[A-Za-z]*[uU]|--(?:proxy-)?user)(?:{_GAP}|=)?)(?P<val>{_WORD})"
)
_USER_PASSWORD = re.compile(
    r"""(?P<lead>(?:\\?["'])?[^:]*:)(?P<val>.*?)(?P<end>(?:\\?["'])?)""", re.DOTALL
)

# curl -H "Name: value" and wget --header="Name: value"
_HEADER = re.compile(rf"(?P<lead>(?<!\S)(?:-H|--header)(?:{_GAP}|=)?)(?P<val>{_WORD})")
_HEADER_VALUE = re.compile(
    r"""(?P<lead>(?:\\?["'])?(?P<key>[\w-]+):\s*(?:(?:Bearer|Basic|Token)\s+)?)"""
    r"""(?P<val>.*?)(?P<end>(?:\\?["'])?)""",
    re.IGNORECASE | re.DOTALL,
)


# A pure variable reference such as ${NAME} carries no secret; a default
# (${NAME:-hunter2}), a literal suffix or a command substitution can.
_PURE_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")

# A Compose variable: $NAME, ${NAME}, ${NAME:-default}, ${NAME:?error}, ... but
# not the escaped $$.
_INTERPOLATION = re.compile(
    r"(?<!\$)\$(?:[A-Za-z_]\w*|\{\w+(?::?-(?P<default>[^{}]*)|[^{}]*)\})"
)


# In a command, $NAME is a reference too, and so is $(cat /run/secrets/name).
_SHELL_REFERENCE = re.compile(r"\$(?:\w+|\{\w+\}|\(\s*cat\s+[\w./-]+\s*\))")


def _is_placeholder(value: str) -> bool:
    """Interpolations, empty values, and already-redacted markers carry no secret material."""
    stripped = value.strip().strip("\"'")
    return (
        not stripped
        or REDACTED in stripped
        or stripped.startswith("__DOCKSEC_ALIAS_")
        or _PURE_REFERENCE.fullmatch(stripped) is not None
    )


def _is_argument_placeholder(value: str) -> bool:
    """Whether a command argument is empty or only a reference.

    The shell does not expand a variable in single quotes.
    """
    stripped = value.strip("\\\"'")
    return not stripped or (
        not value.startswith("'") and _SHELL_REFERENCE.fullmatch(stripped) is not None
    )


def _redact_arguments(content: str) -> Tuple[str, int]:
    """Mask secrets passed as command arguments. Returns (redacted_text, count)."""
    count = 0

    def _mask(match: re.Match, end: str = "") -> str:
        nonlocal count
        value = match.group("val")
        if _is_argument_placeholder(value):
            return match.group(0)
        if REDACTED not in value:  # Else it was counted when it was masked.
            count += 1
        return f"{match.group('lead')}{REDACTED}{end}"

    def _sub_user(match: re.Match) -> str:
        user = _USER_PASSWORD.fullmatch(match.group("val"))
        return match.group("lead") + _mask(user, user.group("end")) if user else match.group(0)

    def _sub_header(match: re.Match) -> str:
        header = _HEADER_VALUE.fullmatch(match.group("val"))
        if not header or not is_redactable_env_key(header.group("key")):
            return match.group(0)
        return match.group("lead") + _mask(header, header.group("end"))

    def _mask_yaml_list(match: re.Match) -> str:
        nonlocal count
        value = match.group("val") if match.group("val") is not None else match.group("rest")
        end = (match.group("end") or "") + (match.group("cr") or "")
        if _is_placeholder(value) or _is_argument_placeholder(value):
            return match.group(0)
        if REDACTED not in value:  # Else it was counted when it was masked.
            count += 1
        return f"{match.group('lead')}{REDACTED}{end}"

    content = _OPTION_YAML_LIST.sub(_mask_yaml_list, content)
    content = _OPTION_EXEC.sub(_mask, content)
    content = _OPTION_VALUE.sub(_mask, content)
    content = _HEADER.sub(_sub_header, content)
    content = _LOGIN_COMMAND.sub(lambda m: _LOGIN_PASSWORD.sub(_mask, m.group()), content)
    content = _CURL_COMMAND.sub(lambda m: _CURL_USER.sub(_sub_user, m.group()), content)
    return content, count


def starts_with_variable(value: str) -> bool:
    """Whether value starts with a Compose variable, $NAME or ${NAME}.

    The escaped $$ is a literal dollar sign, so it does not count.
    """
    return re.match(r"\$[A-Za-z_{]", value) is not None


def url_password_hosts(value: str) -> List[str]:
    """The hosts of every URL in value that embeds a literal (non-placeholder) password.

    Variables are resolved first the way Compose does when none is set: to their
    default (${NAME:-hunter2}), or to nothing.
    """
    found = 1
    while found:  # A default can hold another variable: ${A:-${B}}
        value, found = _INTERPOLATION.subn(lambda m: m.group("default") or "", value)
    return [
        re.sub(r":\d*$", "", host).lower()
        for match in _URL_CREDENTIALS.finditer(value)
        # A MongoDB or Kafka URL can list several hosts.
        for host in re.match(r"[^/?#\s]*", value[match.end():]).group().split(",")
    ]


def has_url_password(value: str) -> bool:
    """Return True if value embeds a literal (non-placeholder) password in a URL."""
    return bool(url_password_hosts(value))




def _compose_yaml_helpers():
    """Import ruamel.yaml (declared in pyproject.toml core dependencies)."""
    from ruamel.yaml import YAML
    from ruamel.yaml.nodes import MappingNode, ScalarNode, SequenceNode
    from ruamel.yaml.scanner import RoundTripScanner

    class _TrackingRoundTripScanner(RoundTripScanner):
        """Capture exact source spans for YAML comments."""

        def __init__(self, loader=None):
            super().__init__(loader)
            self.comment_spans = []

        def fetch_comment(self, comment):
            if comment is not None:
                _, start, end = comment
                self.comment_spans.append((start.index, end.index))
            return super().fetch_comment(comment)

    def _scan_compose_comments(content: str) -> List[Tuple[int, int]]:
        yaml = YAML(typ="rt")
        yaml.Scanner = _TrackingRoundTripScanner
        list(yaml.scan(content))
        return yaml.scanner.comment_spans

    def _compose_scalar_tokens(content: str):
        yaml = YAML(typ="rt")
        return list(yaml.scan(content))

    def _compose_yaml_nodes(content: str):
        validator = YAML(typ="rt")
        validator.allow_duplicate_keys = False
        validator.load(content)

        parser = YAML(typ="rt")
        return parser.compose(content)

    return (
        MappingNode,
        ScalarNode,
        SequenceNode,
        _scan_compose_comments,
        _compose_scalar_tokens,
        _compose_yaml_nodes,
    )


def redact_compose_content(content: str) -> Tuple[str, int]:
    """Redact Compose secrets using YAML source positions.

    Credential-bearing mapping keys (such as ``auth`` or ``credentials``)
    propagate ``secret_context`` fail-closed across their nested scalars,
    while non-secret mappings remain visible. YAML anchors, aliases, and
    merge keys (``<<: *anchor``) are resolved so aliases to secret-bearing
    anchors are redacted at their anchor definition while valid alias syntax
    is preserved. An unconditional second regex pass catches any remaining
    secrets on the same line or in non-secret fields.
    """
    try:
        (
            MappingNode,
            ScalarNode,
            SequenceNode,
            _scan_compose_comments,
            _compose_scalar_tokens,
            _compose_yaml_nodes,
        ) = _compose_yaml_helpers()
        root = _compose_yaml_nodes(content)
        tokens = _compose_scalar_tokens(content)
        comments = _scan_compose_comments(content)
    except Exception as exc:
        raise ValueError("Cannot safely parse Compose YAML for redaction") from exc

    if not isinstance(root, MappingNode):
        raise ValueError("Compose YAML root must be a mapping")

    replacements = []
    known_secrets = set()
    secret_lines = set()
    anchors = {}
    redacted_node_ids = set()
    alias_tokens = [
        token for token in tokens if token.__class__.__name__ == "AliasToken"
    ]

    scalar_tokens = {
        token.start_mark.index: token
        for token in tokens
        if token.__class__.__name__ == "ScalarToken"
    }
    scalar_starts = sorted(scalar_tokens)

    def scalar_span(node):
        first = bisect_left(scalar_starts, node.start_mark.index)
        last = bisect_right(scalar_starts, node.end_mark.index)
        candidates = [
            scalar_tokens[position]
            for position in scalar_starts[first:last]
            if scalar_tokens[position].value == node.value
            and scalar_tokens[position].style == node.style
            and scalar_tokens[position].end_mark.index <= node.end_mark.index
        ]

        if len(candidates) != 1:
            raise ValueError("Ambiguous YAML scalar source position")

        token = candidates[0]
        return token.start_mark.index, token.end_mark.index

    def add_replacement(start, end, secret, yaml_scalar=False, node=None):
        if start >= end:
            return
        if node is not None:
            if id(node) in redacted_node_ids:
                return
            redacted_node_ids.add(id(node))
        replacement = REDACTED
        if yaml_scalar:
            raw = content[start:end]
            quote = raw[0] if raw.startswith(("'", '"')) and raw.endswith(raw[0]) else '"'
            replacement = f"{quote}{REDACTED}{quote}"
        replacements.append((start, end, replacement))
        secret_lines.add(content.count("\n", 0, start))
        if secret:
            known_secrets.add(secret)

    def inspect_scalar(node, secret_key=False, assignment=False):
        start, end = scalar_span(node)
        raw = content[start:end]
        value = node.value

        if secret_key:
            if _is_placeholder(value):
                return
            add_replacement(start, end, value, yaml_scalar=True, node=node)
            return

        if assignment:
            match = re.match(
                r"^([A-Za-z_][A-Za-z0-9_.-]*)=(.*)$",
                value,
                re.DOTALL,
            )
            if match and is_redactable_env_key(match.group(1)):
                secret = match.group(2)
                if not _is_placeholder(secret):
                    value_start = start + len(raw) - len(raw.lstrip())
                    quote_offset = 1 if node.style in ("'", '"') else 0
                    value_start += quote_offset + len(match.group(1)) + 1
                    value_end = end - quote_offset
                    add_replacement(value_start, value_end, secret, node=node)
                    return

        if _PRIVATE_KEY_BLOCK.search(value):
            add_replacement(start, end, value, yaml_scalar=True, node=node)
            return

        updated = value
        for pattern in _SECRET_VALUE_PATTERNS:
            updated = pattern.sub(REDACTED, updated)

        updated = _URL_CREDENTIALS.sub(
            lambda m: f"{m.group('prefix')}{REDACTED}{m.group('at')}",
            updated,
        )

        if updated != value:
            add_replacement(start, end, value, yaml_scalar=True, node=node)

    def index_anchors(node):
        anchor = getattr(node, "anchor", None)
        if anchor:
            anchors[anchor] = node
        if isinstance(node, MappingNode):
            for k, v in node.value:
                index_anchors(k)
                index_anchors(v)
        elif isinstance(node, SequenceNode):
            for item in node.value:
                index_anchors(item)

    def resolve_node(node):
        if node.__class__.__name__ == "AliasNode":
            target_name = getattr(node, "value", None) or getattr(node, "anchor", None)
            return anchors.get(target_name)
        return node

    def walk(node, secret_context=False):
        resolved = resolve_node(node)
        if resolved is None:
            return
        node = resolved

        if isinstance(node, MappingNode):
            for key, value in node.value:
                resolved_key = resolve_node(key)
                is_merge_key = (
                    isinstance(resolved_key, ScalarNode)
                    and str(resolved_key.value) == "<<"
                )
                if is_merge_key:
                    walk(value, secret_context=secret_context)
                    continue

                key_is_secret = secret_context or (
                    isinstance(resolved_key, ScalarNode)
                    and is_redactable_env_key(str(resolved_key.value))
                )

                resolved_val = resolve_node(value)
                if isinstance(resolved_val, ScalarNode):
                    inspect_scalar(resolved_val, secret_key=key_is_secret)
                elif isinstance(resolved_val, (MappingNode, SequenceNode)):
                    walk(resolved_val, secret_context=key_is_secret)

        elif isinstance(node, SequenceNode):
            for child in node.value:
                resolved_child = resolve_node(child)
                if isinstance(resolved_child, ScalarNode):
                    inspect_scalar(
                        resolved_child,
                        secret_key=secret_context,
                        assignment=not secret_context,
                    )
                elif isinstance(resolved_child, (MappingNode, SequenceNode)):
                    walk(resolved_child, secret_context=secret_context)

    try:
        index_anchors(root)
        walk(root)

        for start, end in comments:
            comment = content[start:end]
            comment_line = content.count("\n", 0, start)

            if comment_line in secret_lines:
                replacements.append((start, end, "# " + REDACTED))
                continue

            redacted_comment, _ = redact_content(comment)

            for secret in known_secrets:
                if secret and secret in redacted_comment:
                    redacted_comment = redacted_comment.replace(secret, REDACTED)

            if redacted_comment != comment:
                replacements.append((start, end, redacted_comment))

        replacements = list(dict.fromkeys(replacements))
        replacements.sort(key=lambda item: item[0])

        for previous, current in zip(replacements, replacements[1:]):
            if previous[1] > current[0]:
                raise ValueError("Overlapping YAML redaction spans")

        result = content
        for start, end, replacement in reversed(replacements):
            result = result[:start] + replacement + result[end:]

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Cannot safely redact Compose YAML") from exc

    # Shield exact *alias references on `result` so the unconditional second
    # regex pass redacts neighboring entries and comments on the same line
    # without corrupting YAML alias syntax.
    sentinels = {}
    _ALIAS_REF = re.compile(r"(?<!\S)\*[A-Za-z_][A-Za-z0-9_.-]*")

    def _shield_alias(match: re.Match) -> str:
        token_key = f"__DOCKSEC_ALIAS_{len(sentinels)}__"
        sentinels[token_key] = match.group(0)
        return token_key

    shielded = _ALIAS_REF.sub(_shield_alias, result)
    shielded, extra_count = redact_content(shielded)
    for token_key, alias_literal in sentinels.items():
        shielded = shielded.replace(token_key, alias_literal)

    return shielded, len(replacements) + extra_count


def redact_content(content: str) -> Tuple[str, int]:
    """Mask secret-looking values in content. Returns (redacted_text, count)."""
    count = 0

    def _sub_private_key(match: re.Match) -> str:
        nonlocal count
        count += 1
        return REDACTED

    content = _PRIVATE_KEY_BLOCK.sub(_sub_private_key, content)

    def _sub_eq(match: re.Match) -> str:
        nonlocal count
        key, val = match.group("key"), match.group("val")
        if is_redactable_env_key(key) and not _is_placeholder(val):
            count += 1
            return f"{key}={REDACTED}"
        return match.group(0)

    def _sub_env_space(match: re.Match) -> str:
        nonlocal count
        if is_redactable_env_key(match.group("key")) and not _is_placeholder(match.group("val")):
            count += 1
            return f"{match.group('lead')}{REDACTED}"
        return match.group(0)

    content = _ENV_SPACE.sub(_sub_env_space, content)

    _FLOW_BRACE = re.compile(r"(?<!\$)\{([^{}\n]+)\}")
    _FLOW_ITEM = re.compile(
        r"(?P<lead>(?:^|,)\s*)(?P<quote>[\"']?)(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)(?P=quote)"
        r"(?P<sep>\s*:\s*)(?P<val>\"[^\"]*\"|'[^']*'|[^,}\s#\"']+)"
    )

    def _sub_flow_item(match: re.Match) -> str:
        nonlocal count
        if is_redactable_env_key(match.group("key")) and not _is_placeholder(match.group("val")):
            count += 1
            return f"{match.group('lead')}{match.group('quote')}{match.group('key')}{match.group('quote')}{match.group('sep')}{REDACTED}"
        return match.group(0)

    def _sub_flow_brace(match: re.Match) -> str:
        inner = match.group(1)
        if ":" not in inner or REDACTED in inner:
            return match.group(0)
        return "{" + _FLOW_ITEM.sub(_sub_flow_item, inner) + "}"

    if "{" in content and "}" in content:
        content = _FLOW_BRACE.sub(_sub_flow_brace, content)

    source_lines = content.split("\n")
    index = 0
    while index < len(source_lines):
        header = _ASSIGN_COLON.match(source_lines[index])
        if (
            header
            and header.group("key").upper() not in ("FROM", "RUN", "CMD", "LABEL", "EXPOSE", "ENV", "ADD", "COPY", "ENTRYPOINT", "VOLUME", "USER", "WORKDIR", "ARG", "ONBUILD", "STOPSIGNAL", "HEALTHCHECK", "SHELL")
            and is_redactable_env_key(header.group("key"))
        ):
            indicator = (header.group("val") or "").strip()
            if re.fullmatch(r"[|>](?:[1-9][+-]?|[+-][1-9]?)?", indicator):
                parent_indent = len(source_lines[index]) - len(
                    source_lines[index].lstrip()
                )
                cursor = index + 1
                while cursor < len(source_lines):
                    candidate = source_lines[cursor]
                    if not candidate.strip():
                        cursor += 1
                        continue
                    indent = len(candidate) - len(candidate.lstrip())
                    if indent <= parent_indent:
                        break
                    source_lines[cursor] = candidate[:indent] + REDACTED
                    cursor += 1
                index = cursor
                continue
        index += 1

    lines = []
    for line in source_lines:
        m = _ASSIGN_LIST_ITEM.match(line)
        cm = _ASSIGN_COLON.match(line) if not m else None
        if (
            m
            and is_redactable_env_key(m.group("key"))
            and not _is_placeholder(m.group("item").split("=", 1)[1])
        ):
            count += 1
            quote = m.group("quote")
            comment = _ASSIGN_EQ.sub(_sub_eq, m.group("comment") or "")
            line = f"{m.group('lead')}{quote}{m.group('key')}={REDACTED}{quote}{comment}"
        elif (
            cm
            and is_redactable_env_key(cm.group("key"))
            and not _is_placeholder(cm.group("val") or cm.group("rest"))
        ):
            count += 1
            quote = cm.group("quote")
            comment = _ASSIGN_EQ.sub(_sub_eq, cm.group("comment") or "")
            line = f"{cm.group('lead')}{quote}{cm.group('key')}{quote}{cm.group('sep')}{REDACTED}{comment}"
        else:
            line = _ASSIGN_EQ.sub(_sub_eq, line)

        # Passwords embedded in URL userinfo (scheme://user:password@host).
        def _sub_url(match: re.Match) -> str:
            nonlocal count
            count += 1
            return f"{match.group('prefix')}{REDACTED}{match.group('at')}"

        line = _URL_CREDENTIALS.sub(_sub_url, line)

        # Value-shaped secrets (AWS keys, PATs, JWTs, ...) regardless of key name.
        for pattern in _SECRET_VALUE_PATTERNS:
            line, n = pattern.subn(REDACTED, line)
            count += n

        lines.append(line)

    content, argument_count = _redact_arguments("\n".join(lines))
    return content, count + argument_count
