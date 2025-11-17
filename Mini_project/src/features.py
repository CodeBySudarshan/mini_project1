"""Shared feature engineering logic for the financial health model."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Dict

import numpy as np
import pandas as pd

# Feature lists used in both training and inference.
RAW_NUMERIC_COLUMNS = [
    "customer_tenure",
    "revenue",
    "cost_of_goods_sold",
    "operating_income",
    "total_assets",
    "total_debt",
    "revenue_growth",
    "gross_profit",
    "operating_margin",
    "debt_ratio",
    "log_revenue",
    "some_other_features",
]

NUMERIC_FEATURES = RAW_NUMERIC_COLUMNS + [
    "gross_margin_ratio",
    "income_to_assets",
    "debt_to_equity_proxy",
    "revenue_per_tenure",
    "operating_margin_pct",
    "debt_ratio_pct",
]

CATEGORICAL_FEATURES = ["industry", "region", "company_size"]

# Column name mapping for flexible matching
COLUMN_ALIASES: Dict[str, list[str]] = {
    "customer_tenure": ["tenure", "customer_tenure", "tenure_years", "client_tenure", "years", "customer tenure"],
    "revenue": ["revenue", "sales", "total_revenue", "income", "turnover", "total sales", "revenues"],
    "cost_of_goods_sold": ["cogs", "cost_of_goods_sold", "cost_of_sales", "costs", "cost of goods sold", "cost of sales"],
    "operating_income": ["operating_income", "operating_profit", "ebit", "operating_earnings", "operating income", "operating profit"],
    "total_assets": ["total_assets", "assets", "total_asset", "asset_value", "Total Assets", "total assets", "assets total"],
    "total_debt": ["total_debt", "debt", "total_debt_amount", "liabilities", "Total Liabilities", "total liabilities", "total debt", "debt total"],
    "revenue_growth": ["revenue_growth", "growth", "growth_rate", "revenue_change", "revenue growth", "growth rate"],
    "gross_profit": ["gross_profit", "gross_income", "profit", "gross profit", "gross income"],
    "operating_margin": ["operating_margin", "margin", "profit_margin", "operating_margin_pct", "operating margin", "profit margin"],
    "debt_ratio": ["debt_ratio", "debt_to_assets", "leverage_ratio", "debt_ratio_pct", "debt ratio", "leverage ratio"],
    "log_revenue": ["log_revenue", "log_sales", "ln_revenue", "log revenue", "log sales"],
    "some_other_features": ["some_other_features", "other_features", "misc_features", "other features"],
    "industry": ["industry", "sector", "business_sector", "industry_type", "business sector"],
    "region": ["region", "location", "geography", "area", "geographic region"],
    "company_size": ["company_size", "size", "business_size", "scale", "company size", "business size"],
    # New columns from financial_data_filled.csv
    "Total Assets": ["Total Assets", "total_assets", "assets", "total assets", "asset_value", "total_asset"],
    "Total Liabilities": ["Total Liabilities", "total_liabilities", "liabilities", "total liabilities", "total_debt", "debt"],
    "Equity": ["Equity", "equity", "shareholders_equity", "shareholders equity", "owner equity", "stockholders equity"],
    "Cash & Cash Equivalents": ["Cash & Cash Equivalents", "cash_and_equivalents", "cash", "cash equivalents", "cash & cash equivalents", "cash_and_cash_equivalents"],
    "Long-Term Debt": ["Long-Term Debt", "long_term_debt", "long term debt", "long-term debt", "lt debt", "longterm debt"],
}

# Default values for missing numeric columns (median-like defaults)
DEFAULT_NUMERIC_VALUES: Dict[str, float] = {
    "customer_tenure": 40.0,
    "revenue": 10000.0,
    "cost_of_goods_sold": 5600.0,
    "operating_income": 1200.0,
    "total_assets": 7800.0,
    "total_debt": 7000.0,
    "revenue_growth": 0.0,
    "gross_profit": 4400.0,
    "operating_margin": 0.10,
    "debt_ratio": 0.85,
    "log_revenue": 9.2,
    "some_other_features": 0.0,
}

# Default values for missing categorical columns
DEFAULT_CATEGORICAL_VALUES: Dict[str, str] = {
    "industry": "Unknown",
    "region": "Unknown",
    "company_size": "SME",
}


def find_best_column_match(user_col: str, target_columns: list[str], threshold: float = 0.6) -> str | None:
    """Find the best matching column name from user input to target columns.
    
    Uses fuzzy matching to handle variations like 'tenure' -> 'customer_tenure'.
    """
    user_col_lower = user_col.lower().strip()
    
    # First, try exact match (case-insensitive)
    for target in target_columns:
        if user_col_lower == target.lower():
            return target
    
    # Try alias matching
    for target, aliases in COLUMN_ALIASES.items():
        if target in target_columns:
            for alias in aliases:
                if user_col_lower == alias.lower():
                    return target
    
    # Try fuzzy string matching
    best_match = None
    best_score = threshold
    
    for target in target_columns:
        target_lower = target.lower()
        # Check if user column contains target or vice versa
        if user_col_lower in target_lower or target_lower in user_col_lower:
            score = SequenceMatcher(None, user_col_lower, target_lower).ratio()
            if score > best_score:
                best_score = score
                best_match = target
    
    return best_match


def map_columns_flexible(df: pd.DataFrame) -> pd.DataFrame:
    """Map user-provided column names to expected column names using flexible matching."""
    mapped_df = df.copy()
    column_mapping: Dict[str, str] = {}
    
    # Get all expected columns including new ones from the CSV
    all_expected = RAW_NUMERIC_COLUMNS + CATEGORICAL_FEATURES
    # Add new columns that might be in the CSV
    additional_columns = ["Total Assets", "Total Liabilities", "Equity", "Cash & Cash Equivalents", "Long-Term Debt"]
    all_expected = list(set(all_expected + additional_columns))
    
    for user_col in df.columns:
        match = find_best_column_match(user_col, all_expected)
        if match and match != user_col:
            column_mapping[user_col] = match
    
    if column_mapping:
        mapped_df = mapped_df.rename(columns=column_mapping)
    
    return mapped_df


def fill_missing_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing columns with default values to allow partial data predictions."""
    filled_df = df.copy()
    
    # Fill missing numeric columns
    for col in RAW_NUMERIC_COLUMNS:
        if col not in filled_df.columns:
            filled_df[col] = DEFAULT_NUMERIC_VALUES.get(col, 0.0)
        else:
            # Fill NaN values in existing columns with defaults
            if filled_df[col].isna().any():
                default_val = DEFAULT_NUMERIC_VALUES.get(col, filled_df[col].median())
                filled_df[col] = filled_df[col].fillna(default_val)
    
    # Fill missing categorical columns
    for col in CATEGORICAL_FEATURES:
        if col not in filled_df.columns:
            filled_df[col] = DEFAULT_CATEGORICAL_VALUES.get(col, "Unknown")
        else:
            # Fill NaN values in existing columns with defaults
            if filled_df[col].isna().any():
                default_val = DEFAULT_CATEGORICAL_VALUES.get(col, "Unknown")
                filled_df[col] = filled_df[col].fillna(default_val)
    
    return filled_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that capture additional financial insights.
    
    Handles missing columns gracefully by using defaults or computing from available data.
    """
    engineered = df.copy()
    
    # Ensure all required columns exist (with defaults if missing)
    engineered = fill_missing_columns(engineered)
    
    # Compute derived features safely
    if "revenue" in engineered.columns and "gross_profit" in engineered.columns:
        engineered["gross_margin_ratio"] = np.where(
            engineered["revenue"] != 0,
            engineered["gross_profit"] / engineered["revenue"],
            0.0,
        )
    else:
        engineered["gross_margin_ratio"] = 0.0
    
    if "operating_income" in engineered.columns and "total_assets" in engineered.columns:
        engineered["income_to_assets"] = np.where(
            engineered["total_assets"] != 0,
            engineered["operating_income"] / engineered["total_assets"],
            0.0,
        )
    else:
        engineered["income_to_assets"] = 0.0
    
    if "total_assets" in engineered.columns and "total_debt" in engineered.columns:
        equity_proxy = engineered["total_assets"] - engineered["total_debt"]
        if "debt_ratio" in engineered.columns:
            debt_ratio_fallback = engineered["debt_ratio"]
        else:
            debt_ratio_fallback = pd.Series([0.85] * len(engineered))
        engineered["debt_to_equity_proxy"] = np.where(
            equity_proxy != 0,
            engineered["total_debt"] / equity_proxy,
            debt_ratio_fallback,
        )
    else:
        if "debt_ratio" in engineered.columns:
            engineered["debt_to_equity_proxy"] = engineered["debt_ratio"]
        else:
            engineered["debt_to_equity_proxy"] = 0.85
    
    if "revenue" in engineered.columns and "customer_tenure" in engineered.columns:
        engineered["revenue_per_tenure"] = np.where(
            engineered["customer_tenure"] != 0,
            engineered["revenue"] / engineered["customer_tenure"],
            engineered["revenue"],
        )
    else:
        if "revenue" in engineered.columns:
            engineered["revenue_per_tenure"] = engineered["revenue"]
        else:
            engineered["revenue_per_tenure"] = 0.0
    
    if "operating_margin" in engineered.columns:
        engineered["operating_margin_pct"] = engineered["operating_margin"] * 100
    else:
        engineered["operating_margin_pct"] = 10.0
    
    if "debt_ratio" in engineered.columns:
        engineered["debt_ratio_pct"] = engineered["debt_ratio"] * 100
    else:
        engineered["debt_ratio_pct"] = 85.0

    return engineered


def derive_financial_health_label(df: pd.DataFrame) -> pd.Series:
    """Derive a binary financial health label based on key ratios."""
    healthy_mask = (
        (df["risk_score"] <= 0.92)
        & (df["debt_ratio"] <= 0.90)
        & (df["operating_margin"] >= 0.09)
        & (df["revenue_growth"] >= -0.015)
    )
    return np.where(healthy_mask, 1, 0)


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure required columns are present in input data.
    
    Note: This is now lenient - missing columns will be filled with defaults.
    This function mainly checks that we have at least some data to work with.
    """
    if df.empty:
        raise ValueError("Input data is empty. Please provide at least one row of data.")
    
    if len(df.columns) == 0:
        raise ValueError("Input data has no columns. Please check your file format.")
    
    # Warn if very few columns, but don't fail
    if len(df.columns) < 3:
        import warnings
        warnings.warn(
            f"Only {len(df.columns)} column(s) detected. Predictions may be less accurate "
            "with limited data. Consider providing more financial metrics.",
            UserWarning
        )


__all__ = [
    "RAW_NUMERIC_COLUMNS",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "COLUMN_ALIASES",
    "DEFAULT_NUMERIC_VALUES",
    "DEFAULT_CATEGORICAL_VALUES",
    "find_best_column_match",
    "map_columns_flexible",
    "fill_missing_columns",
    "engineer_features",
    "derive_financial_health_label",
    "validate_required_columns",
]


