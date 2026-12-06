
import re
import math
import ipaddress
import tldextract

from collections import Counter
from urllib.parse import urlsplit
from functools import lru_cache


EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
    include_psl_private_domains=True
)


SUSPICIOUS_WORDS = [
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "confirm",
    "password",
    "signin",
    "banking",
    "wallet",
    "payment",
    "support"
]


FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "domain_length",
    "tld_length",
    "subdomain_count",
    "hostname_label_count",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "equals_count",
    "ampersand_count",
    "at_count",
    "percent_count",
    "hash_count",
    "digit_count",
    "letter_count",
    "special_char_count",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "hostname_digit_count",
    "hostname_digit_ratio",
    "hostname_hyphen_count",
    "path_depth",
    "query_parameter_count",
    "unique_char_count",
    "url_entropy",
    "hostname_entropy",
    "path_entropy",
    "has_ip_address",
    "has_explicit_port",
    "has_userinfo",
    "has_punycode",
    "suspicious_word_count",
    "max_consecutive_digits"
]


def calculate_entropy(text):

    if not text:
        return 0.0

    frequencies = Counter(text)

    length = len(text)

    return -sum(
        (count / length) * math.log2(count / length)
        for count in frequencies.values()
    )


def check_ip_address(hostname):

    try:
        ipaddress.ip_address(hostname)
        return 1

    except ValueError:
        return 0


@lru_cache(maxsize=100000)
def domain_information(hostname):

    if check_ip_address(hostname):
        return hostname, "", 0

    extracted = EXTRACTOR(hostname)

    subdomains = (
        extracted.subdomain.split(".")
        if extracted.subdomain else []
    )

    return (
        extracted.domain,
        extracted.suffix,
        len(subdomains)
    )


def extract_url_features(url):

    url = str(url).strip()

    if not url:
        raise ValueError("Empty URL")

    if re.search(r"\s|[\x00-\x1f\x7f]", url):
        raise ValueError("URL contains invalid whitespace")

    scheme_neutral_url = re.sub(
        r"^https?://",
        "",
        url,
        flags=re.IGNORECASE
    )

    if scheme_neutral_url.startswith("//"):
        scheme_neutral_url = scheme_neutral_url[2:]

    if re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        scheme_neutral_url
    ):
        raise ValueError("Unsupported URL scheme")

    parsed = urlsplit("http://" + scheme_neutral_url)

    if not parsed.hostname:
        raise ValueError("URL has no valid hostname")

    hostname = (
        parsed.hostname
        .lower()
        .rstrip(".")
        .encode("idna")
        .decode("ascii")
    )

    path = parsed.path

    query = parsed.query

    fragment = parsed.fragment

    domain, suffix, subdomain_count = (
        domain_information(hostname)
    )

    length = len(scheme_neutral_url)

    digits = sum(
        char.isdigit()
        for char in scheme_neutral_url
    )

    letters = sum(
        char.isalpha()
        for char in scheme_neutral_url
    )

    special_chars = length - digits - letters

    hostname_digits = sum(
        char.isdigit()
        for char in hostname
    )

    lower_url = scheme_neutral_url.lower()

    digit_sequences = re.findall(
        r"\d+",
        scheme_neutral_url
    )

    features = {

        "url_length": length,

        "hostname_length": len(hostname),

        "path_length": len(path),

        "query_length": len(query),

        "fragment_length": len(fragment),

        "domain_length": len(domain),

        "tld_length": len(suffix),

        "subdomain_count": subdomain_count,

        "hostname_label_count": len(
            hostname.split(".")
        ),

        "dot_count": scheme_neutral_url.count("."),

        "hyphen_count": scheme_neutral_url.count("-"),

        "underscore_count": scheme_neutral_url.count("_"),

        "slash_count": scheme_neutral_url.count("/"),

        "question_count": scheme_neutral_url.count("?"),

        "equals_count": scheme_neutral_url.count("="),

        "ampersand_count": scheme_neutral_url.count("&"),

        "at_count": scheme_neutral_url.count("@"),

        "percent_count": scheme_neutral_url.count("%"),

        "hash_count": scheme_neutral_url.count("#"),

        "digit_count": digits,

        "letter_count": letters,

        "special_char_count": special_chars,

        "digit_ratio": digits / max(length, 1),

        "letter_ratio": letters / max(length, 1),

        "special_char_ratio": (
            special_chars / max(length, 1)
        ),

        "hostname_digit_count": hostname_digits,

        "hostname_digit_ratio": (
            hostname_digits / max(len(hostname), 1)
        ),

        "hostname_hyphen_count": hostname.count("-"),

        "path_depth": len([
            part for part in path.split("/")
            if part
        ]),

        "query_parameter_count": len([
            part for part in query.split("&")
            if part
        ]),

        "unique_char_count": len(
            set(scheme_neutral_url)
        ),

        "url_entropy": calculate_entropy(
            scheme_neutral_url
        ),

        "hostname_entropy": calculate_entropy(
            hostname
        ),

        "path_entropy": calculate_entropy(path),

        "has_ip_address": check_ip_address(hostname),

        "has_explicit_port": int(
            parsed.port is not None
        ),

        "has_userinfo": int(
            parsed.username is not None
            or parsed.password is not None
        ),

        "has_punycode": int(
            "xn--" in hostname
        ),

        "suspicious_word_count": sum(
            word in lower_url
            for word in SUSPICIOUS_WORDS
        ),

        "max_consecutive_digits": max(
            [len(value) for value in digit_sequences],
            default=0
        )

    }

    return features
