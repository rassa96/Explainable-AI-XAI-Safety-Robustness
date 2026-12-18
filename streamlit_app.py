from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from loan_ai.auth import (
    AuthError,
    has_reset_pin,
    login_user,
    register_user,
    reset_password,
    update_account_security,
)
from loan_ai.config import DEFAULT_APPLICANT, MODEL_PATH
from loan_ai.data import load_data
from loan_ai.explain import explain_prediction, explanation_text
from loan_ai.model import ModelBundle, train_model
from loan_ai.safety import decision_from_probability, fairness_report, robustness_report, validate_applicant


st.set_page_config(page_title="SafeLoan AI", page_icon="🏦", layout="wide")
st.title("SafeLoan AI")
st.caption("Explainable, robust, and safety-aware default-risk screening")

st.session_state.setdefault("authenticated_username", None)
st.session_state.setdefault("auth_feedback", None)
st.session_state.setdefault("show_password_reset", False)
st.session_state.setdefault("pending_pin_setup_username", None)


def register_from_form() -> None:
    username = st.session_state.get("register_username", "")
    password = st.session_state.get("register_password", "")
    confirmation = st.session_state.get("register_password_confirmation", "")
    reset_pin = st.session_state.get("register_reset_pin", "")
    reset_pin_confirmation = st.session_state.get("register_reset_pin_confirmation", "")
    try:
        if password != confirmation:
            raise AuthError("Passwords do not match.")
        if reset_pin != reset_pin_confirmation:
            raise AuthError("Reset PINs do not match.")
        st.session_state.authenticated_username = register_user(username, password, reset_pin)
        st.session_state.auth_feedback = ("success", "Account created.")
    except AuthError as error:
        st.session_state.auth_feedback = ("error", str(error))
    finally:
        st.session_state.pop("register_password", None)
        st.session_state.pop("register_password_confirmation", None)
        st.session_state.pop("register_reset_pin", None)
        st.session_state.pop("register_reset_pin_confirmation", None)


def login_from_form() -> None:
    username = st.session_state.get("login_username", "")
    password = st.session_state.get("login_password", "")
    try:
        if login_user(username, password):
            normalized = username.strip().casefold()
            if has_reset_pin(normalized):
                st.session_state.authenticated_username = normalized
                st.session_state.auth_feedback = None
            else:
                st.session_state.pending_pin_setup_username = normalized
                st.session_state.auth_feedback = (
                    "info",
                    "Set a new 6–8 character password and reset PIN to finish updating your account.",
                )
        else:
            st.session_state.auth_feedback = ("error", "Invalid username or password.")
    finally:
        st.session_state.pop("login_password", None)


def update_legacy_account_from_form() -> None:
    username = st.session_state.pending_pin_setup_username
    current_password = st.session_state.get("current_password", "")
    new_password = st.session_state.get("updated_password", "")
    confirmation = st.session_state.get("updated_password_confirmation", "")
    reset_pin = st.session_state.get("updated_reset_pin", "")
    pin_confirmation = st.session_state.get("updated_reset_pin_confirmation", "")
    try:
        if new_password != confirmation:
            raise AuthError("Passwords do not match.")
        if reset_pin != pin_confirmation:
            raise AuthError("Reset PINs do not match.")
        if update_account_security(username, current_password, new_password, reset_pin):
            st.session_state.authenticated_username = username
            st.session_state.pending_pin_setup_username = None
            st.session_state.auth_feedback = None
        else:
            st.session_state.auth_feedback = ("error", "Current password is incorrect.")
    except AuthError as error:
        st.session_state.auth_feedback = ("error", str(error))
    finally:
        for key in (
            "current_password",
            "updated_password",
            "updated_password_confirmation",
            "updated_reset_pin",
            "updated_reset_pin_confirmation",
        ):
            st.session_state.pop(key, None)


def reset_password_from_form() -> None:
    username = st.session_state.get("reset_username", "")
    reset_pin = st.session_state.get("reset_pin", "")
    password = st.session_state.get("new_password", "")
    confirmation = st.session_state.get("new_password_confirmation", "")
    try:
        if password != confirmation:
            raise AuthError("Passwords do not match.")
        if reset_password(username, reset_pin, password):
            st.session_state.auth_feedback = ("success", "Password reset. You can now log in.")
            st.session_state.show_password_reset = False
        else:
            st.session_state.auth_feedback = (
                "error",
                "Username or reset PIN is invalid, or reset attempts are temporarily locked.",
            )
    except AuthError as error:
        st.session_state.auth_feedback = ("error", str(error))
    finally:
        st.session_state.pop("reset_pin", None)
        st.session_state.pop("new_password", None)
        st.session_state.pop("new_password_confirmation", None)


def show_reset_form() -> None:
    st.session_state.show_password_reset = True
    st.session_state.auth_feedback = None


def show_login_form() -> None:
    st.session_state.show_password_reset = False
    st.session_state.auth_feedback = None


def log_out() -> None:
    st.session_state.authenticated_username = None


if st.session_state.authenticated_username is None:
    st.subheader("Sign in or create an account")
    feedback = st.session_state.auth_feedback
    if feedback is not None:
        kind, message = feedback
        if kind == "success":
            st.success(message)
        elif kind == "info":
            st.info(message)
        else:
            st.error(message)

    if st.session_state.pending_pin_setup_username is not None:
        st.subheader("Update account security")
        with st.form("legacy_account_setup_form"):
            st.text_input("Current password", key="current_password", type="password", max_chars=1024)
            st.text_input(
                "New password (6–8 characters)",
                key="updated_password",
                type="password",
                max_chars=8,
            )
            st.text_input(
                "Confirm new password",
                key="updated_password_confirmation",
                type="password",
                max_chars=8,
            )
            st.text_input(
                "Choose a 6-digit reset PIN",
                key="updated_reset_pin",
                type="password",
                max_chars=6,
            )
            st.text_input(
                "Confirm reset PIN",
                key="updated_reset_pin_confirmation",
                type="password",
                max_chars=6,
            )
            st.form_submit_button(
                "Update account",
                type="primary",
                on_click=update_legacy_account_from_form,
            )
    elif st.session_state.show_password_reset:
        st.subheader("Reset password")
        with st.form("password_reset_form"):
            st.text_input("Username", key="reset_username", max_chars=32)
            st.text_input("6-digit reset PIN", key="reset_pin", type="password", max_chars=6)
            st.text_input("New password (6–8 characters)", key="new_password", type="password", max_chars=8)
            st.text_input(
                "Confirm new password",
                key="new_password_confirmation",
                type="password",
                max_chars=8,
            )
            st.form_submit_button("Reset password", type="primary", on_click=reset_password_from_form)
        st.button("Back to log in", on_click=show_login_form)
    else:
        login_tab, register_tab = st.tabs(["Log in", "Register"])
        with login_tab:
            with st.form("login_form"):
                st.text_input("Username", key="login_username", max_chars=32)
                st.text_input("Password", type="password", key="login_password", max_chars=1024)
                st.form_submit_button("Log in", type="primary", on_click=login_from_form)
            st.button("Forgot password?", on_click=show_reset_form)

        with register_tab:
            with st.form("register_form"):
                st.text_input("Username", key="register_username", max_chars=32)
                st.text_input(
                    "Password (6–8 characters)",
                    type="password",
                    key="register_password",
                    max_chars=8,
                )
                st.text_input(
                    "Confirm password",
                    type="password",
                    key="register_password_confirmation",
                    max_chars=8,
                )
                st.text_input(
                    "Choose a 6-digit reset PIN",
                    key="register_reset_pin",
                    type="password",
                    max_chars=6,
                )
                st.text_input(
                    "Confirm reset PIN",
                    key="register_reset_pin_confirmation",
                    type="password",
                    max_chars=6,
                )
                st.form_submit_button("Create account", type="primary", on_click=register_from_form)
    st.stop()

if "bundle" not in st.session_state:
    st.session_state.bundle = ModelBundle.load(MODEL_PATH) if MODEL_PATH.exists() else None
if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

with st.sidebar:
    st.caption(f"Signed in as {st.session_state.authenticated_username}")
    st.button("Log out", on_click=log_out)
    st.divider()
    st.header("Model")
    if st.session_state.bundle is None:
        st.warning("No trained model was found. Train a demo model or add Home Credit data first.")
    else:
        st.success(f"Loaded: {st.session_state.bundle.dataset_kind}")
    max_rows = st.number_input("Training rows", min_value=2_000, max_value=50_000, value=8_000, step=1_000)
    if st.button("Train / retrain model", width="stretch"):
        with st.spinner("Training model and evaluating robustness..."):
            data, is_demo = load_data(max_rows=max_rows)
            bundle, evaluation = train_model(data, demo_data=is_demo)
            bundle.save(MODEL_PATH)
            st.session_state.bundle = bundle
            st.session_state.evaluation = evaluation
        st.rerun()

    st.divider()
    st.markdown(
        "Place Kaggle's `application_train.csv` in `data/`. Without it, a clearly labelled synthetic demo dataset is used."
    )

bundle = st.session_state.bundle
if bundle is None:
    st.info("Use the sidebar to train a model, then return here for a decision.")
    st.stop()

metrics = bundle.metrics
metric_columns = st.columns(3)
metric_columns[0].metric("Accuracy", f"{metrics.accuracy:.1%}")
metric_columns[1].metric("F1 score", f"{metrics.f1:.1%}")
metric_columns[2].metric("ROC AUC", f"{metrics.roc_auc:.3f}")

prediction_tab, audit_tab = st.tabs(["Applicant assessment", "Model audit"])

with prediction_tab:
    st.subheader("Applicant details")
    fields: dict[str, object] = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        fields["AMT_INCOME_TOTAL"] = st.number_input("Annual income", 0.0, 100_000_000.0, DEFAULT_APPLICANT["AMT_INCOME_TOTAL"], 10_000.0)
        fields["AMT_CREDIT"] = st.number_input("Loan amount", 0.0, 20_000_000.0, DEFAULT_APPLICANT["AMT_CREDIT"], 10_000.0)
        fields["AMT_ANNUITY"] = st.number_input("Annual repayment", 0.0, 5_000_000.0, DEFAULT_APPLICANT["AMT_ANNUITY"], 1_000.0)
        fields["AMT_GOODS_PRICE"] = st.number_input("Purchase price", 0.0, 20_000_000.0, DEFAULT_APPLICANT["AMT_GOODS_PRICE"], 10_000.0)
    with c2:
        age = st.slider("Age", 18, 100, 35)
        employed_years = st.slider("Employment tenure (years)", 0, 80, 5)
        fields["DAYS_BIRTH"] = -age * 365.25
        fields["DAYS_EMPLOYED"] = -employed_years * 365.25
        fields["EXT_SOURCE_1"] = st.slider("External credit score 1", 0.0, 1.0, 0.50)
        fields["EXT_SOURCE_2"] = st.slider("External credit score 2", 0.0, 1.0, 0.55)
    with c3:
        fields["EXT_SOURCE_3"] = st.slider("External credit score 3", 0.0, 1.0, 0.50)
        for feature, label in [
            ("NAME_EDUCATION_TYPE", "Education"),
            ("NAME_FAMILY_STATUS", "Family status"),
            ("NAME_HOUSING_TYPE", "Housing"),
        ]:
            options = bundle.category_values[feature]
            default = DEFAULT_APPLICANT[feature]
            index = options.index(default) if default in options else 0
            fields[feature] = st.selectbox(label, options, index=index)

    if st.button("Assess application", type="primary"):
        validation = validate_applicant(fields)
        if not validation.valid:
            for error in validation.errors:
                st.error(error)
            st.stop()
        applicant = pd.DataFrame([fields])
        with st.spinner("Producing prediction and explanation..."):
            probability = bundle.predict_proba(applicant)
            decision = decision_from_probability(probability)
            explanations = explain_prediction(bundle, applicant)

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Decision")
            st.metric("Estimated default probability", f"{probability:.1%}")
            if decision == "APPROVE":
                st.success("APPROVE — pass to normal lending policy checks")
            elif decision == "REJECT":
                st.error("REJECT — manual appeal remains available")
            else:
                st.warning("HUMAN REVIEW — confidence is too uncertain for automation")
            st.caption("Demonstration only. The model does not make final credit decisions.")
        with right:
            st.subheader("Top explanation factors")
            for text in explanation_text(explanations):
                st.write(f"- {text}")

            figure, axis = plt.subplots(figsize=(6, 3.5))
            axis.barh(
                [item.feature for item in explanations][::-1],
                [item.contribution for item in explanations][::-1],
                color=["#D9534F" if item.contribution > 0 else "#2E8B57" for item in explanations][::-1],
            )
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_xlabel("SHAP contribution to default risk")
            st.pyplot(figure)

with audit_tab:
    st.subheader("Robustness and fairness")
    if st.session_state.evaluation is None:
        st.info("Retrain with the sidebar to generate a held-out audit report for this session.")
    else:
        report = robustness_report(bundle, st.session_state.evaluation)
        audit = fairness_report(st.session_state.evaluation)
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction stability", f"{report['prediction_stability']:.1%}")
        c2.metric("Prediction churn", f"{report['prediction_churn']:.1%}")
        c3.metric("Mean probability shift", f"{report['mean_probability_shift']:.3f}")
        st.dataframe(audit, hide_index=True, width="stretch")
        st.caption(
            "Demographic parity and equal opportunity should be reviewed together with data quality, "
            "legal requirements, and business context. Gender is used only for this audit, not as a model feature."
        )

