
import json
import re
import hashlib
import ipaddress

from pathlib import Path
from urllib.parse import urlsplit
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from feature_extraction import (
    extract_url_features,
    FEATURE_NAMES
)


BASE_DIR = Path(__file__).resolve().parent

ASSETS_DIR = BASE_DIR / "assets"

MAX_URL_LENGTH = 30000


def sha256_file(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(block)

    return hasher.hexdigest()


@lru_cache(maxsize=1)
def load_deployment():

    specification_path = (
        ASSETS_DIR /
        "Frozen_Final_Model_Specification.json"
    )

    with open(
        specification_path,
        "r",
        encoding="utf-8"
    ) as file:

        specification = json.load(file)

    primary = specification["primary_deployment"]

    security = specification["security_focused_deployment"]

    if primary["model_file"] != security["model_file"]:

        raise RuntimeError(
            "Deployment modes reference different models."
        )

    model_path = ASSETS_DIR / primary["model_file"]

    expected_hash = specification[
        "candidate_configurations"
    ][
        primary["model_name"]
    ]["sha256"]

    if sha256_file(model_path) != expected_hash:

        raise RuntimeError(
            "Deployment model integrity verification failed."
        )

    feature_path = BASE_DIR / "feature_extraction.py"

    if sha256_file(feature_path) != specification[
        "feature_extraction_module_sha256"
    ]:

        raise RuntimeError(
            "Feature extraction integrity verification failed."
        )

    model = joblib.load(model_path)

    selected_features = specification["feature_names"]

    if list(FEATURE_NAMES) != selected_features:

        raise RuntimeError(
            "Feature order does not match the frozen model."
        )

    if not np.array_equal(
        model.classes_,
        np.array([0, 1])
    ):

        raise RuntimeError(
            "Unexpected model class configuration."
        )

    if model.n_features_in_ != len(selected_features):

        raise RuntimeError(
            "Unexpected model feature count."
        )

    if hasattr(model, "feature_names_in_"):

        if list(model.feature_names_in_) != selected_features:

            raise RuntimeError(
                "Model feature names do not match."
            )

    for config in [primary, security]:

        if not 0 <= float(config["threshold"]) <= 1:

            raise RuntimeError(
                "Invalid classification threshold."
            )

    return model, specification


def validate_url(url):

    if not isinstance(url, str):

        raise ValueError(
            "Please enter a URL as text."
        )

    if len(url) > MAX_URL_LENGTH:

        raise ValueError(
            "The submitted URL is too long."
        )

    # Reject control characters before stripping whitespace.
    if re.search(r"[\x00-\x1f\x7f]", url):

        raise ValueError(
            "The URL contains unsupported control characters."
        )

    url = url.strip()

    if not url:

        raise ValueError(
            "Please enter a website URL."
        )

    if re.search(r"\s", url):

        raise ValueError(
            "The URL contains internal whitespace."
        )

    scheme_match = re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        url
    )

    if scheme_match:

        scheme = scheme_match.group()[:-3].lower()

        if scheme not in ["http", "https"]:

            raise ValueError(
                "Only HTTP and HTTPS URLs are supported."
            )

        parsing_url = url

    elif url.startswith("//"):

        parsing_url = "http:" + url

    else:

        parsing_url = "http://" + url

    try:

        parsed = urlsplit(parsing_url)

        hostname = parsed.hostname

        # Accessing port verifies that it is valid.
        parsed.port

    except (ValueError, UnicodeError):

        raise ValueError(
            "The URL could not be parsed correctly."
        )

    if not hostname:

        raise ValueError(
            "A valid hostname is required."
        )

    hostname = hostname.rstrip(".")

    try:

        ipaddress.ip_address(hostname)

    except ValueError:

        try:

            ascii_hostname = (
                hostname.encode("idna").decode("ascii")
            )

        except UnicodeError:

            raise ValueError(
                "The hostname contains unsupported characters."
            )

        labels = ascii_hostname.split(".")

        if len(labels) < 2:

            raise ValueError(
                "Please enter a complete website domain."
            )

        if len(ascii_hostname) > 253:

            raise ValueError(
                "The hostname is too long."
            )

        for label in labels:

            if not re.fullmatch(
                r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?",
                label
            ):

                raise ValueError(
                    "The hostname is not supported."
                )

    return url


def prepare_features(url):

    validated_url = validate_url(url)

    model, specification = load_deployment()

    features = extract_url_features(
        validated_url
    )

    selected_features = specification["feature_names"]

    values = np.asarray(

        [
            features[name]
            for name in selected_features
        ],

        dtype=np.float32

    )

    if values.shape != (40,):

        raise RuntimeError(
            "Unexpected feature matrix dimensions."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "The URL produced invalid numerical features."
        )

    if (values < 0).any():

        raise ValueError(
            "The URL produced unsupported feature values."
        )

    frame = pd.DataFrame(

        [values],

        columns=selected_features

    )

    return frame


def explain_prediction(model, frame):

    matrix = xgb.DMatrix(

        frame,

        feature_names=list(frame.columns)

    )

    contributions = model.get_booster().predict(

        matrix,

        pred_contribs=True,

        approx_contribs=False

    )[0]

    values = contributions[:-1]

    base_value = float(contributions[-1])

    explanation = pd.DataFrame({

        "Feature": frame.columns,

        "Feature_Value": frame.iloc[0].to_numpy(),

        "SHAP_Contribution": values

    })

    explanation["Absolute_Contribution"] = (
        explanation["SHAP_Contribution"].abs()
    )

    explanation["Direction"] = np.where(

        explanation["SHAP_Contribution"] > 0,

        "Increases phishing score",

        np.where(

            explanation["SHAP_Contribution"] < 0,

            "Decreases phishing score",

            "Neutral"

        )

    )

    explanation = explanation.sort_values(

        "Absolute_Contribution",

        ascending=False

    ).reset_index(drop=True)

    raw_margin = (
        base_value +
        float(np.sum(values, dtype=np.float64))
    )

    return explanation, base_value, raw_margin


def analyse_url(
    url,
    mode="Balanced",
    include_explanation=True
):

    model, specification = load_deployment()

    supported_modes = {

        "Balanced": "primary_deployment",

        "Security-Focused":
            "security_focused_deployment"

    }

    if mode not in supported_modes:

        raise ValueError(
            "Unsupported detection mode."
        )

    threshold = float(

        specification[
            supported_modes[mode]
        ]["threshold"]

    )

    frame = prepare_features(url)

    score = float(

        model.predict_proba(frame)[0, 1]

    )

    if not np.isfinite(score) or not 0 <= score <= 1:

        raise RuntimeError(
            "The model returned an invalid score."
        )

    prediction = int(
        score >= threshold
    )

    result = {

        "mode": mode,

        "score": score,

        "threshold": threshold,

        "prediction": prediction,

        "classification": (
            "Potential phishing"
            if prediction == 1
            else "Likely legitimate"
        ),

        "features": frame.iloc[0].to_dict(),

        "model_name": specification[
            "primary_deployment"
        ]["model_name"]

    }

    if include_explanation:

        explanation, base_value, raw_margin = (

            explain_prediction(
                model,
                frame
            )

        )

        result["explanation"] = explanation

        result["base_value"] = base_value

        result["raw_margin"] = raw_margin

    return result
