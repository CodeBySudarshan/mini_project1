"""Streamlit app for the financial health classifier."""
##  run app/streamlit_app.streamlitpy ##
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
import sys
from typing import Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Set style for better-looking plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('default')
sns.set_palette("husl")

try:
    import pdfplumber
except ImportError:  
    pdfplumber = None  

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.features import ( 
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_NUMERIC_COLUMNS,
    COLUMN_ALIASES,
    engineer_features,
    map_columns_flexible,
    validate_required_columns,
    find_best_column_match,
)

MODEL_PATH = BASE_DIR / "models" / "financial_health_model.joblib"
METRICS_PATH = BASE_DIR / "reports" / "financial_health_metrics.json"


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            "Model artifact missing. Run `python src/train_financial_health_model.py` first."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> Optional[dict]:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric columns to proper numeric types."""
    converted = df.copy()
    # Ensure unique column names first
    if converted.columns.duplicated().any():
        seen = {}
        new_cols = []
        for col in converted.columns:
            if col in seen:
                seen[col] += 1
                new_cols.append(f"{col}.{seen[col]}")
            else:
                seen[col] = 0
                new_cols.append(col)
        converted.columns = new_cols
    
    # Try to convert all columns that look numeric
    for col in converted.columns:
        try:
            # Use .loc to ensure we get a Series, not a DataFrame
            col_series = converted.loc[:, col]
            if hasattr(col_series, 'dtype') and col_series.dtype == 'object':
                # Try to convert to numeric
                numeric_series = pd.to_numeric(col_series, errors='coerce')
                # If more than 50% converted successfully, use numeric version
                if len(converted) > 0 and numeric_series.notna().sum() / len(converted) > 0.5:
                    converted[col] = numeric_series
        except (KeyError, AttributeError, TypeError):
            # Skip columns that can't be processed
            continue
    return converted


def ensure_unique_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame has unique column names and index for styling compatibility."""
    df_copy = df.copy()
    df_copy = df_copy.reset_index(drop=True)
    
    # Make column names unique by adding suffixes if duplicates exist
    if df_copy.columns.duplicated().any():
        seen = {}
        new_cols = []
        for col in df_copy.columns:
            if col in seen:
                seen[col] += 1
                new_cols.append(f"{col}.{seen[col]}")
            else:
                seen[col] = 0
                new_cols.append(col)
        df_copy.columns = new_cols
    
    return df_copy


def score_table_relevance(frame: pd.DataFrame) -> tuple[int, list[str], list[str]]:
    """Score a DataFrame based on how many relevant financial columns it contains.
    
    Returns:
        tuple: (score, list of matched columns, list of all columns found)
    """
    if frame.empty or len(frame.columns) == 0:
        return (0, [], [])
    
    all_columns_found = [str(col) for col in frame.columns]
    
    # Get all expected column names and their aliases
    all_expected = RAW_NUMERIC_COLUMNS + CATEGORICAL_FEATURES
    additional_columns = ["Total Assets", "Total Liabilities", "Equity", "Cash & Cash Equivalents", "Long-Term Debt"]
    all_expected = list(set(all_expected + additional_columns))
    
    # Expanded list of financial keywords to search for
    financial_keywords = [
        'revenue', 'sales', 'income', 'profit', 'assets', 'debt', 'liabilities', 
        'equity', 'margin', 'ratio', 'turnover', 'cogs', 'cost', 'expense',
        'cash', 'receivables', 'payables', 'inventory', 'capital', 'investment',
        'earnings', 'ebit', 'ebitda', 'net', 'gross', 'operating', 'financial',
        'balance', 'sheet', 'statement', 'p&l', 'profit and loss', 'cash flow',
        'current', 'non-current', 'long-term', 'short-term', 'fixed', 'intangible',
        'shareholders', 'stockholders', 'retained', 'reserves', 'depreciation',
        'amortization', 'interest', 'tax', 'dividend', 'share', 'stock'
    ]
    
    # Flatten all aliases into a searchable list
    all_search_terms = set()
    for col in all_expected:
        all_search_terms.add(col.lower())
        if col in COLUMN_ALIASES:
            for alias in COLUMN_ALIASES[col]:
                all_search_terms.add(alias.lower())
    
    matched_columns = []
    score = 0
    potential_matches = []
    
    # Check each column in the frame
    for col in frame.columns:
        col_str = str(col)
        col_lower = col_str.lower().strip()
        col_clean = col_lower.replace('_', ' ').replace('-', ' ').replace('.', ' ')
        
        # Try to find the best match using the existing function
        match = find_best_column_match(col_str, all_expected)
        if match:
            matched_columns.append(f"{col} → {match}")
            score += 3  # High score for direct matches
            continue
        
        # Check for exact or partial matches in search terms
        found_match = False
        for search_term in all_search_terms:
            if search_term in col_lower or col_lower in search_term:
                match = find_best_column_match(col_str, all_expected)
                if match:
                    matched_columns.append(f"{col} → {match}")
                    score += 2
                    found_match = True
                    break
        
        if not found_match:
            # Check if column contains any financial keywords
            for keyword in financial_keywords:
                if keyword in col_clean:
                    # Try fuzzy matching
                    match = find_best_column_match(col_str, all_expected, threshold=0.4)
                    if match:
                        matched_columns.append(f"{col} → {match}")
                        score += 1
                        found_match = True
                        break
                    else:
                        # Store as potential match even if not exact
                        potential_matches.append(col_str)
                        score += 0.5  # Small score for keyword match
                        break
    
    # Add potential matches that weren't exact
    if potential_matches and not matched_columns:
        matched_columns.extend([f"{col} (potential financial column)" for col in potential_matches[:5]])
    
    # Bonus for having numeric data
    numeric_cols = frame.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) >= 3:
        score += 2
    elif len(numeric_cols) >= 1:
        score += 1
    
    # Bonus for table size (more rows = more data)
    if len(frame) > 10:
        score += 2
    elif len(frame) > 5:
        score += 1
    
    return (int(score), matched_columns, all_columns_found)


def extract_pdf(upload: BytesIO) -> tuple[pd.DataFrame, dict]:
    """Extract tables from PDF, trying multiple strategies for complex documents like annual reports."""
    if pdfplumber is None:
        raise RuntimeError("Install `pdfplumber` to enable PDF ingestion.")

    all_tables = []
    all_frames = []
    
    # Reset file pointer to beginning
    upload.seek(0)
    
    try:
        with pdfplumber.open(upload) as pdf:
            total_pages = len(pdf.pages)
            
            # Strategy 1: Extract all tables from all pages
            for page_num, page in enumerate(pdf.pages):
                try:
                    # Try extracting tables with different settings for better results
                    # First try default settings
                    tables = page.extract_tables()
                    
                    # If no tables found, try with different table settings
                    if not tables:
                        tables = page.extract_tables(table_settings={
                            "vertical_strategy": "lines_strict",
                            "horizontal_strategy": "lines_strict"
                        })
                    
                    # If still no tables, try text-based extraction
                    if not tables:
                        tables = page.extract_tables(table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "text"
                        })
                    
                    if tables:
                        for table_idx, table in enumerate(tables):
                            if table and len(table) > 0:
                                # Clean up the table data
                                cleaned_table = []
                                for row in table:
                                    if row:  # Skip None rows
                                        # Clean each cell (remove None, convert to string)
                                        cleaned_row = [str(cell).strip() if cell is not None else '' for cell in row]
                                        if any(cell for cell in cleaned_row):  # Skip empty rows
                                            cleaned_table.append(cleaned_row)
                                
                                if len(cleaned_table) > 1:  # Need at least header + 1 row
                                    try:
                                        # Use first row as header
                                        header = cleaned_table[0]
                                        rows = cleaned_table[1:]
                                        
                                        # Create DataFrame
                                        frame = pd.DataFrame(rows, columns=header)
                                        
                                        # Clean up: remove completely empty rows and columns
                                        frame = frame.dropna(how='all').dropna(axis=1, how='all')
                                        
                                        if not frame.empty and len(frame.columns) > 0:
                                            all_frames.append(frame)
                                    except Exception as e:
                                        # Skip this table if it can't be converted
                                        continue
                except Exception as e:
                    # Continue to next page if this one fails
                    continue
            
            # Strategy 2: Score all tables and find the one with most relevant financial columns
            if all_frames:
                # Score each table based on financial column relevance
                scored_tables = []
                for frame in all_frames:
                    score, matched_cols, all_cols = score_table_relevance(frame)
                    scored_tables.append((score, matched_cols, all_cols, frame))
                
                # Sort by score (highest first)
                scored_tables.sort(key=lambda x: x[0], reverse=True)
                
                # Get the best table
                best_score, best_matched_cols, best_all_cols, best_frame = scored_tables[0]
                
                # Prepare extraction info for display
                extraction_info = {
                    'total_tables_found': len(all_frames),
                    'best_score': best_score,
                    'matched_columns': best_matched_cols,
                    'all_columns_found': best_all_cols,
                    'all_scores': [(s, len(mc)) for s, mc, _, _ in scored_tables[:5]]  # Top 5 scores
                }
                
                return best_frame, extraction_info
            
            # Strategy 3: If no tables found, try text extraction and parsing
            upload.seek(0)
            with pdfplumber.open(upload) as pdf:
                text_content = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        text_content.append(text)
                
                if text_content:
                    # Try to find tabular data in text
                    full_text = '\n'.join(text_content)
                    # Look for patterns that might indicate tabular data
                    lines = full_text.split('\n')
                    
                    # Try to find lines with multiple values separated by spaces/tabs
                    potential_rows = []
                    for line in lines:
                        # Split by multiple spaces or tabs
                        parts = [p.strip() for p in line.split() if p.strip()]
                        if len(parts) >= 3:  # At least 3 columns
                            potential_rows.append(parts)
                    
                    if len(potential_rows) > 1:
                        try:
                            # Use first row as header
                            header = potential_rows[0]
                            rows = potential_rows[1:]
                            frame = pd.DataFrame(rows, columns=header[:len(rows[0])] if rows else [])
                            if not frame.empty:
                                # Score this text-based table too
                                score, matched_cols, all_cols = score_table_relevance(frame)
                                extraction_info = {
                                    'total_tables_found': 1,
                                    'best_score': score,
                                    'matched_columns': matched_cols,
                                    'all_columns_found': all_cols,
                                    'all_scores': [(score, len(matched_cols))]
                                }
                                return frame, extraction_info
                        except Exception:
                            pass
            
            # If we still haven't found anything, raise an informative error
            raise ValueError(
                f"No readable table detected in the PDF ({total_pages} pages scanned). "
                "The PDF might contain images, scanned documents, or non-tabular data. "
                "Please try converting the PDF to CSV or Excel format, or ensure the PDF contains extractable tables."
            )
            
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise ValueError(
            f"Error extracting data from PDF: {str(e)}. "
            "Please ensure the PDF contains extractable tables or try converting to CSV/Excel format."
        )


def read_uploaded(uploaded_file) -> tuple[pd.DataFrame, Optional[dict]]:
    """Read uploaded file in various formats (CSV, Excel, JSON, PDF).
    
    Returns:
        tuple: (DataFrame, extraction_info_dict or None)
    """
    name = uploaded_file.name.lower()
    
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file), None
    
    if name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(uploaded_file), None
        except ImportError:
            raise ValueError(
                "Excel support requires `openpyxl`. Install with: pip install openpyxl"
            )
    
    if name.endswith(".json"):
        return pd.read_json(uploaded_file), None
    
    if name.endswith(".pdf"):
        return extract_pdf(uploaded_file)
    
    raise ValueError(
        f"Unsupported file type: {name}. Supported formats: CSV, Excel (.xlsx, .xls), JSON, PDF"
    )


def create_prediction_pie_chart(preds: np.ndarray) -> plt.Figure:
    """Create a pie chart showing the distribution of predictions."""
    fig, ax = plt.subplots(figsize=(8, 6))
    healthy_count = (preds == 1).sum()
    at_risk_count = (preds == 0).sum()
    
    labels = ['Healthy', 'At Risk']
    sizes = [healthy_count, at_risk_count]
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0.05)
    
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
           shadow=True, startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
    ax.set_title('Financial Health Prediction Distribution', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def create_health_comparison_bar(engineered: pd.DataFrame, preds: np.ndarray) -> plt.Figure:
    """Create bar chart comparing key metrics for healthy vs at-risk companies."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Key Financial Metrics: Healthy vs At Risk', fontsize=16, fontweight='bold', y=1.02)
    
    df_with_pred = engineered.copy()
    df_with_pred['health_status'] = np.where(preds == 1, 'Healthy', 'At Risk')
    
    metrics = [
        ('operating_margin', 'Operating Margin', axes[0, 0]),
        ('debt_ratio', 'Debt Ratio', axes[0, 1]),
        ('revenue_growth', 'Revenue Growth', axes[1, 0]),
        ('gross_margin_ratio', 'Gross Margin Ratio', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        if metric in df_with_pred.columns:
            sns.barplot(data=df_with_pred, x='health_status', y=metric, ax=ax, 
                       hue='health_status', palette=['#2ecc71', '#e74c3c'], legend=False)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Health Status', fontsize=10)
            ax.set_ylabel(title, fontsize=10)
            ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    return fig


def create_metric_histograms(engineered: pd.DataFrame, preds: np.ndarray) -> plt.Figure:
    """Create histograms showing distribution of key metrics by health status."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Distribution of Financial Metrics by Health Status', fontsize=16, fontweight='bold', y=1.02)
    
    df_with_pred = engineered.copy()
    df_with_pred['health_status'] = np.where(preds == 1, 'Healthy', 'At Risk')
    
    metrics = [
        ('revenue', 'Revenue Distribution', axes[0, 0]),
        ('total_assets', 'Total Assets Distribution', axes[0, 1]),
        ('operating_income', 'Operating Income Distribution', axes[1, 0]),
        ('total_debt', 'Total Debt Distribution', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        if metric in df_with_pred.columns:
            for status in ['Healthy', 'At Risk']:
                data = df_with_pred[df_with_pred['health_status'] == status][metric]
                if len(data) > 0:
                    ax.hist(data, alpha=0.6, label=status, bins=20, 
                           color='#2ecc71' if status == 'Healthy' else '#e74c3c')
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.legend()
    
    plt.tight_layout()
    return fig


def create_probability_distribution(probs: np.ndarray, preds: np.ndarray) -> plt.Figure:
    """Create histogram showing probability distribution for healthy predictions."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    healthy_probs = probs[preds == 1]
    at_risk_probs = probs[preds == 0]
    
    ax.hist(healthy_probs, bins=20, alpha=0.7, label='Healthy', color='#2ecc71', edgecolor='black')
    ax.hist(at_risk_probs, bins=20, alpha=0.7, label='At Risk', color='#e74c3c', edgecolor='black')
    
    ax.set_xlabel('Probability of Being Healthy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Prediction Probabilities', fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_correlation_heatmap(engineered: pd.DataFrame) -> plt.Figure:
    """Create correlation heatmap for key financial metrics."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Select key numeric columns for correlation
    key_cols = ['revenue', 'operating_income', 'total_assets', 'total_debt', 
                'operating_margin', 'debt_ratio', 'revenue_growth', 'gross_margin_ratio']
    available_cols = [col for col in key_cols if col in engineered.columns]
    
    if len(available_cols) > 1:
        corr_data = engineered[available_cols].corr()
        sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
                   annot_kws={'size': 9})
        ax.set_title('Correlation Matrix of Key Financial Metrics', 
                    fontsize=14, fontweight='bold', pad=15)
    else:
        ax.text(0.5, 0.5, 'Insufficient data for correlation analysis', 
               ha='center', va='center', fontsize=12, transform=ax.transAxes)
        ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def create_metric_boxplots(engineered: pd.DataFrame, preds: np.ndarray) -> plt.Figure:
    """Create box plots comparing metrics between healthy and at-risk companies."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Financial Metrics Comparison: Healthy vs At Risk (Box Plots)', 
                fontsize=16, fontweight='bold', y=1.02)
    
    df_with_pred = engineered.copy()
    df_with_pred['health_status'] = np.where(preds == 1, 'Healthy', 'At Risk')
    
    metrics = [
        ('operating_margin', 'Operating Margin', axes[0, 0]),
        ('debt_ratio', 'Debt Ratio', axes[0, 1]),
        ('revenue_growth', 'Revenue Growth', axes[1, 0]),
        ('gross_margin_ratio', 'Gross Margin Ratio', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        if metric in df_with_pred.columns:
            sns.boxplot(data=df_with_pred, x='health_status', y=metric, ax=ax, 
                       hue='health_status', palette=['#2ecc71', '#e74c3c'], legend=False)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Health Status', fontsize=10)
            ax.set_ylabel(title, fontsize=10)
            ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    return fig


def get_ratio_definitions() -> dict:
    """Return dictionary of financial ratio definitions with formulas."""
    return {
        "debt_ratio": {
            "name": "Debt Ratio",
            "formula_latex": r"\text{Debt Ratio} = \frac{\text{Total Debt}}{\text{Total Assets}}",
            "formula_text": "Debt Ratio = Total Debt ÷ Total Assets",
            "description": "Measures the proportion of a company's assets that are financed by debt. A lower ratio indicates less financial risk.",
            "good_range": "< 0.60 (60%)",
            "interpretation": "Lower is better. A ratio above 0.60 means more than 60% of assets are debt-financed, indicating higher financial risk."
        },
        "operating_margin": {
            "name": "Operating Margin",
            "formula_latex": r"\text{Operating Margin} = \frac{\text{Operating Income}}{\text{Revenue}}",
            "formula_text": "Operating Margin = Operating Income ÷ Revenue",
            "description": "Shows what percentage of revenue remains after paying for variable costs of production. Indicates operational efficiency.",
            "good_range": "> 0.10 (10%)",
            "interpretation": "Higher is better. A margin above 10% indicates strong operational efficiency and profitability."
        },
        "gross_margin_ratio": {
            "name": "Gross Margin Ratio",
            "formula_latex": r"\text{Gross Margin Ratio} = \frac{\text{Gross Profit}}{\text{Revenue}}",
            "formula_text": "Gross Margin Ratio = Gross Profit ÷ Revenue",
            "description": "Measures the percentage of revenue that exceeds the cost of goods sold. Shows production efficiency and pricing power.",
            "good_range": "> 0.30 (30%)",
            "interpretation": "Higher is better. Indicates how much profit is made after direct costs, before operating expenses."
        },
        "income_to_assets": {
            "name": "Return on Assets (ROA)",
            "formula_latex": r"\text{ROA} = \frac{\text{Operating Income}}{\text{Total Assets}}",
            "formula_text": "ROA = Operating Income ÷ Total Assets",
            "description": "Measures how efficiently a company uses its assets to generate operating income. Shows asset utilization efficiency.",
            "good_range": "> 0.05 (5%)",
            "interpretation": "Higher is better. Indicates how well management is using company assets to generate profits."
        },
        "revenue_growth": {
            "name": "Revenue Growth Rate",
            "formula_latex": r"\text{Revenue Growth} = \frac{\text{Current Revenue} - \text{Previous Revenue}}{\text{Previous Revenue}}",
            "formula_text": "Revenue Growth = (Current Revenue - Previous Revenue) ÷ Previous Revenue",
            "description": "Measures the percentage increase in revenue over time. Indicates business expansion and market demand.",
            "good_range": "> 0 (positive growth)",
            "interpretation": "Positive growth is good. Consistent growth indicates a healthy, expanding business."
        },
        "debt_to_equity_proxy": {
            "name": "Debt-to-Equity Ratio",
            "formula_latex": r"\text{Debt-to-Equity} = \frac{\text{Total Debt}}{\text{Total Assets} - \text{Total Debt}}",
            "formula_text": "Debt-to-Equity = Total Debt ÷ (Total Assets - Total Debt)",
            "description": "Compares total debt to shareholders' equity. Shows the balance between debt and equity financing.",
            "good_range": "< 1.0",
            "interpretation": "Lower is better. A ratio below 1.0 means the company has more equity than debt, indicating financial stability."
        }
    }


def generate_health_explanation(engineered_row: pd.Series, prediction: int, probability: float) -> dict:
    """Generate detailed explanation for why a company is healthy or at risk."""
    reasons = []
    concerns = []
    
    # Define thresholds for good/bad metrics
    thresholds = {
        "debt_ratio": {"good": 0.60, "bad": 0.90},
        "operating_margin": {"good": 0.10, "bad": 0.05},
        "gross_margin_ratio": {"good": 0.30, "bad": 0.20},
        "income_to_assets": {"good": 0.05, "bad": 0.02},
        "revenue_growth": {"good": 0.0, "bad": -0.05},
        "debt_to_equity_proxy": {"good": 1.0, "bad": 2.0}
    }
    
    # Check each metric
    if "debt_ratio" in engineered_row and not pd.isna(engineered_row["debt_ratio"]):
        debt_ratio = float(engineered_row["debt_ratio"])
        if debt_ratio <= thresholds["debt_ratio"]["good"]:
            reasons.append(f"✅ **Debt Ratio is excellent** ({debt_ratio:.2%}) - Low debt relative to assets indicates strong financial stability")
        elif debt_ratio <= thresholds["debt_ratio"]["bad"]:
            if prediction == 1:
                reasons.append(f"✅ **Debt Ratio is acceptable** ({debt_ratio:.2%}) - Moderate debt level is manageable")
            else:
                concerns.append(f"⚠️ **Debt Ratio is moderate** ({debt_ratio:.2%}) - Could be improved for better financial health")
        else:
            concerns.append(f"⚠️ **Debt Ratio is high** ({debt_ratio:.2%}) - High debt relative to assets increases financial risk")
    
    if "operating_margin" in engineered_row and not pd.isna(engineered_row["operating_margin"]):
        op_margin = float(engineered_row["operating_margin"])
        if op_margin >= thresholds["operating_margin"]["good"]:
            reasons.append(f"✅ **Operating Margin is strong** ({op_margin:.2%}) - High operational efficiency and profitability")
        elif op_margin >= thresholds["operating_margin"]["bad"]:
            if prediction == 1:
                reasons.append(f"✅ **Operating Margin is acceptable** ({op_margin:.2%}) - Adequate operational performance")
            else:
                concerns.append(f"⚠️ **Operating Margin is moderate** ({op_margin:.2%}) - Could be improved for better profitability")
        else:
            concerns.append(f"⚠️ **Operating Margin is low** ({op_margin:.2%}) - Low profitability indicates operational inefficiency")
    
    if "gross_margin_ratio" in engineered_row and not pd.isna(engineered_row["gross_margin_ratio"]):
        gross_margin = float(engineered_row["gross_margin_ratio"])
        if gross_margin >= thresholds["gross_margin_ratio"]["good"]:
            reasons.append(f"✅ **Gross Margin Ratio is excellent** ({gross_margin:.2%}) - Strong pricing power and production efficiency")
        elif gross_margin >= thresholds["gross_margin_ratio"]["bad"]:
            if prediction == 1:
                reasons.append(f"✅ **Gross Margin Ratio is acceptable** ({gross_margin:.2%}) - Adequate profit margin after direct costs")
            else:
                concerns.append(f"⚠️ **Gross Margin Ratio is moderate** ({gross_margin:.2%}) - Could be improved for better margins")
        else:
            concerns.append(f"⚠️ **Gross Margin Ratio is low** ({gross_margin:.2%}) - Low margins indicate pricing or cost control issues")
    
    if "income_to_assets" in engineered_row and not pd.isna(engineered_row["income_to_assets"]):
        roa = float(engineered_row["income_to_assets"])
        if roa >= thresholds["income_to_assets"]["good"]:
            reasons.append(f"✅ **Return on Assets (ROA) is strong** ({roa:.2%}) - Efficient use of assets to generate income")
        elif roa >= thresholds["income_to_assets"]["bad"]:
            if prediction == 1:
                reasons.append(f"✅ **Return on Assets (ROA) is acceptable** ({roa:.2%}) - Reasonable asset utilization")
            else:
                concerns.append(f"⚠️ **Return on Assets (ROA) is moderate** ({roa:.2%}) - Asset utilization could be improved")
        else:
            concerns.append(f"⚠️ **Return on Assets (ROA) is low** ({roa:.2%}) - Poor asset utilization efficiency")
    
    if "revenue_growth" in engineered_row and not pd.isna(engineered_row["revenue_growth"]):
        growth = float(engineered_row["revenue_growth"])
        if growth >= thresholds["revenue_growth"]["good"]:
            reasons.append(f"✅ **Revenue Growth is positive** ({growth:.2%}) - Business is expanding and growing")
        elif growth >= thresholds["revenue_growth"]["bad"]:
            concerns.append(f"⚠️ **Revenue Growth is stagnant** ({growth:.2%}) - No significant growth observed")
        else:
            concerns.append(f"⚠️ **Revenue Growth is negative** ({growth:.2%}) - Declining revenue indicates business contraction")
    
    if "debt_to_equity_proxy" in engineered_row and not pd.isna(engineered_row["debt_to_equity_proxy"]):
        dte = float(engineered_row["debt_to_equity_proxy"])
        if dte <= thresholds["debt_to_equity_proxy"]["good"]:
            reasons.append(f"✅ **Debt-to-Equity Ratio is healthy** ({dte:.2f}) - Good balance between debt and equity financing")
        elif dte <= thresholds["debt_to_equity_proxy"]["bad"]:
            concerns.append(f"⚠️ **Debt-to-Equity Ratio is moderate** ({dte:.2f}) - Higher debt relative to equity")
        else:
            concerns.append(f"⚠️ **Debt-to-Equity Ratio is high** ({dte:.2f}) - Excessive debt relative to equity increases risk")
    
    # If healthy but no reasons found, add a general positive message
    if prediction == 1 and len(reasons) == 0:
        reasons.append("✅ **Overall financial health is positive** - The model indicates healthy financial status based on multiple factors")
    
    # If at risk but no concerns found, add a general warning
    if prediction == 0 and len(concerns) == 0:
        concerns.append("⚠️ **Financial health needs attention** - The model indicates potential risk factors that require monitoring")
    
    return {
        "reasons": reasons,
        "concerns": concerns,
        "prediction": "Healthy" if prediction == 1 else "At Risk",
        "confidence": probability
    }


def create_key_ratios_bar(engineered: pd.DataFrame) -> plt.Figure:
    """Create horizontal bar chart of average key ratios."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ratio_cols = ['operating_margin', 'debt_ratio', 'gross_margin_ratio', 
                  'income_to_assets', 'revenue_growth']
    available_ratios = {col: engineered[col].mean() for col in ratio_cols if col in engineered.columns}
    
    if available_ratios:
        ratios_df = pd.DataFrame(list(available_ratios.items()), columns=['Metric', 'Average Value'])
        ratios_df['Metric'] = ratios_df['Metric'].str.replace('_', ' ').str.title()
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(ratios_df)))
        bars = ax.barh(ratios_df['Metric'], ratios_df['Average Value'], color=colors, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, ratios_df['Average Value'])):
            ax.text(val, i, f' {val:.3f}', va='center', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('Average Value', fontsize=12, fontweight='bold')
        ax.set_title('Average Key Financial Ratios', fontsize=14, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    return fig


def sidebar_info() -> None:
    st.sidebar.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
            <h2 style='color: white; text-align: center; margin: 0;'>📊 Model Snapshot</h2>
        </div>
    """, unsafe_allow_html=True)
    
    metrics = load_metrics()
    if metrics:
        roc_auc = metrics.get("roc_auc")
        if roc_auc is not None:
            st.sidebar.markdown(f"""
                <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                            padding: 15px; border-radius: 10px; text-align: center; margin-bottom: 10px;'>
                    <h3 style='color: white; margin: 0;'>ROC-AUC Score</h3>
                    <h1 style='color: white; margin: 10px 0;'>{roc_auc:.3f}</h1>
                </div>
            """, unsafe_allow_html=True)
        report = metrics.get("classification_report", {})
        if isinstance(report, dict) and "1" in report:
            st.sidebar.markdown(f"""
                <div style='background: #f8f9fa; padding: 10px; border-radius: 8px; border-left: 4px solid #667eea;'>
                    <p style='margin: 5px 0;'><strong>Precision:</strong> {report['1']['precision']:.2f}</p>
                    <p style='margin: 5px 0;'><strong>Recall:</strong> {report['1']['recall']:.2f}</p>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.sidebar.info("📈 Metrics will appear after training.")

    st.sidebar.markdown("""
        <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
                    padding: 15px; border-radius: 10px; margin-top: 20px;'>
            <h3 style='color: white; margin-top: 0;'>✨ Features</h3>
        </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("""
        <div style='background: #e8f4f8; padding: 15px; border-radius: 8px; margin-top: 10px;'>
            <p style='margin: 5px 0;'><strong>📁 File Types:</strong> CSV, Excel, JSON, PDF</p>
            <p style='margin: 5px 0;'><strong>🔀 Flexible Columns:</strong> Auto-matching names</p>
            <p style='margin: 5px 0;'><strong>📊 Partial Data:</strong> Works with any columns</p>
            <p style='margin: 5px 0;'><strong>🎯 Single Column:</strong> Predict with minimal data</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("""
        <div style='background: #fff3cd; padding: 15px; border-radius: 8px; margin-top: 10px; border-left: 4px solid #ffc107;'>
            <h4 style='margin-top: 0; color: #856404;'>💡 Column Aliases</h4>
            <p style='margin: 3px 0; font-size: 0.9em;'><code>tenure</code> → customer_tenure</p>
            <p style='margin: 3px 0; font-size: 0.9em;'><code>sales</code> → revenue</p>
            <p style='margin: 3px 0; font-size: 0.9em;'><code>debt</code> → total_debt</p>
            <p style='margin: 3px 0; font-size: 0.9em;'><code>assets</code> → total_assets</p>
        </div>
    """, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Financial Health Prediction", 
        layout="wide",
        page_icon="💰",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for colorful design
    st.markdown("""
        <style>
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 30px;
            border-radius: 15px;
            color: white;
            text-align: center;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        .main-header h1 {
            color: white;
            font-size: 2.5em;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .main-header p {
            color: #f0f0f0;
            font-size: 1.2em;
            margin: 10px 0 0 0;
        }
        .metric-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .section-header {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            padding: 15px 20px;
            border-radius: 10px;
            color: white;
            margin: 20px 0 15px 0;
            font-size: 1.5em;
            font-weight: bold;
        }
        .info-box {
            background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            padding: 15px;
            border-radius: 10px;
            color: white;
            margin: 10px 0;
        }
        .success-box {
            background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);
            padding: 15px;
            border-radius: 10px;
            color: white;
            margin: 10px 0;
        }
        .warning-box {
            background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
            padding: 15px;
            border-radius: 10px;
            color: #333;
            margin: 10px 0;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px 10px 0 0;
            padding: 10px 20px;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }
        /* Hide images in sidebar */
        [data-testid="stSidebar"] [data-testid="stImage"],
        [data-testid="stSidebar"] img,
        [data-testid="stSidebar"] [data-testid="stFullScreenFrame"] {
            display: none !important;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Colorful header
    st.markdown("""
        <div class="main-header">
            <h1>💰 Financial Health Prediction</h1>
            <p>AI-Powered Financial Analysis & Prediction System</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
                    padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
            <p style='margin: 0; font-size: 1.1em; color: #333;'>
                📊 Upload your financial statement data to get instant insights about whether your company is 
                <strong style='color: #2ecc71;'>Healthy</strong> or 
                <strong style='color: #e74c3c;'>At Risk</strong> using our advanced machine learning model.
            </p>
        </div>
    """, unsafe_allow_html=True)

    sidebar_info()

    uploaded = st.file_uploader(
        "Upload financial data file", 
        type=["csv", "xlsx", "xls", "json", "pdf"],
        help="Supports CSV, Excel, JSON, and PDF files. Column names can be flexible (e.g., 'tenure' will match 'customer_tenure')."
    )
    if uploaded is None:
        st.info("Awaiting file upload.")
        return

    try:
        # Show progress for PDF files
        if uploaded.name.lower().endswith('.pdf'):
            with st.spinner("📄 Extracting tables from PDF and searching for financial columns... This may take a moment for complex documents."):
                raw_df, pdf_info = read_uploaded(uploaded)
            
            # Display PDF extraction results
            if pdf_info:
                st.success(f"✅ PDF processed successfully! Found {pdf_info['total_tables_found']} table(s).")
                
                # Always show what columns were found
                st.markdown("""
                    <div style='background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); 
                                padding: 20px; border-radius: 10px; margin: 15px 0; color: white;'>
                        <h3 style='margin: 0 0 15px 0; color: white;'>🔍 PDF Extraction Results</h3>
                    </div>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**📊 Relevance Score:** {pdf_info['best_score']}")
                    st.markdown(f"**📋 Tables Analyzed:** {pdf_info['total_tables_found']}")
                with col2:
                    st.markdown(f"**✅ Matched Columns:** {len(pdf_info.get('matched_columns', []))}")
                    st.markdown(f"**📝 Total Columns Found:** {len(pdf_info.get('all_columns_found', []))}")
                
                # Show all columns found in the PDF
                if pdf_info.get('all_columns_found'):
                    with st.expander("📋 View All Columns Found in PDF", expanded=True):
                        st.markdown("**All columns extracted from the PDF:**")
                        cols_display = ", ".join([f"`{col}`" for col in pdf_info['all_columns_found']])
                        st.markdown(cols_display)
                        
                        # Show as a list for better readability
                        st.markdown("**Column List:**")
                        for i, col in enumerate(pdf_info['all_columns_found'], 1):
                            st.markdown(f"{i}. `{col}`")
                
                # Show column matching information
                if pdf_info.get('matched_columns'):
                    st.markdown("""
                        <div style='background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                                    padding: 15px; border-radius: 10px; margin: 15px 0; color: white;'>
                            <h4 style='margin: 0 0 10px 0; color: white;'>✅ Column Mappings Detected</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    for match in pdf_info['matched_columns']:
                        st.markdown(f"- {match}")
                else:
                    st.warning("""
                        ⚠️ **No standard financial columns were automatically detected.**
                        
                        The table may use different naming conventions. However, the app will still try to process the data using flexible column matching. 
                        Common financial terms that will be recognized include: revenue, sales, income, profit, assets, debt, liabilities, equity, margin, ratio, etc.
                    """)
                    
                    # Show suggestions
                    if pdf_info.get('all_columns_found'):
                        st.info("""
                            💡 **Tip:** If your PDF columns don't match standard names, the app will still attempt to:
                            - Match columns using flexible name matching
                            - Use default values for missing columns
                            - Process the data with whatever columns are available
                            
                            Check the "Column Mapping & Analysis" section below to see how your columns are being mapped.
                        """)
            else:
                st.success("✅ PDF processed successfully!")
        else:
            raw_df, _ = read_uploaded(uploaded)
    except Exception as err:  # noqa: BLE001
        error_msg = str(err)
        if "pdf" in uploaded.name.lower():
            st.error(f"❌ Failed to extract data from PDF: {error_msg}")
            st.info("💡 **Tips for PDF extraction:**\n"
                   "- Ensure the PDF contains extractable tables (not scanned images)\n"
                   "- Try converting the PDF to CSV or Excel format\n"
                   "- Make sure the PDF is not password-protected\n"
                   "- For scanned PDFs, use OCR software first")
        else:
            st.error(f"Failed to read file: {error_msg}")
        return

    if raw_df.empty:
        st.error("The uploaded file appears to be empty. Please check your file.")
        return

    # Show original columns with colorful styling
    st.markdown('<div class="section-header">📊 Uploaded Data Preview</div>', unsafe_allow_html=True)
    st.markdown(f"""
        <div style='background: #e8f4f8; padding: 15px; border-radius: 10px; margin-bottom: 15px; border-left: 5px solid #4facfe;'>
            <p style='margin: 0; font-size: 1.1em;'><strong>🔍 Detected columns:</strong> 
            <span style='color: #667eea;'>{', '.join(raw_df.columns.tolist())}</span></p>
        </div>
    """, unsafe_allow_html=True)
    
    # Ensure unique columns before styling
    raw_df_display = ensure_unique_columns(raw_df.head())
    
    try:
        st.dataframe(raw_df_display.style.background_gradient(cmap='Blues', axis=0), use_container_width=True)
    except (ValueError, KeyError):
        st.dataframe(raw_df_display, use_container_width=True)

    # Validate basic requirements
    try:
        validate_required_columns(raw_df)
    except ValueError as err:
        st.error(str(err))
        return

    # Map columns flexibly with colorful display
    st.markdown('<div class="section-header">🔄 Column Mapping & Analysis</div>', unsafe_allow_html=True)
    original_cols = raw_df.columns.tolist()
    mapped_df = map_columns_flexible(raw_df)
    mapped_cols = mapped_df.columns.tolist()
    
    # Show mapping information
    mapping_info = []
    for orig, mapped in zip(original_cols, mapped_cols):
        if orig != mapped:
            mapping_info.append(f"`{orig}` → `{mapped}`")
    
    if mapping_info:
        st.markdown(f"""
            <div class="success-box">
                <h4 style='margin: 0 0 10px 0;'>✅ Column Name Mappings Detected</h4>
                <ul style='margin: 0; padding-left: 20px;'>
                    {''.join([f'<li style="margin: 5px 0;">{info}</li>' for info in mapping_info])}
                </ul>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style='background: #d4edda; padding: 15px; border-radius: 10px; border-left: 5px solid #28a745; margin: 10px 0;'>
                <p style='margin: 0; color: #155724;'>ℹ️ No column name mappings needed - all columns matched directly!</p>
            </div>
        """, unsafe_allow_html=True)
    
    # Show which columns were found vs missing
    all_expected = set(RAW_NUMERIC_COLUMNS + CATEGORICAL_FEATURES)
    found_cols = set(mapped_df.columns).intersection(all_expected)
    missing_cols = all_expected - found_cols
    
    col1, col2 = st.columns(2)
    with col1:
        if found_cols:
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); 
                            padding: 15px; border-radius: 10px; color: white;'>
                    <h4 style='margin: 0 0 10px 0;'>✅ Found {len(found_cols)} Matching Column(s)</h4>
                    <p style='margin: 0; font-size: 0.9em;'>{', '.join(sorted(found_cols))}</p>
                </div>
            """, unsafe_allow_html=True)
    
    with col2:
        if missing_cols:
            st.markdown(f"""
                <div class="warning-box">
                    <h4 style='margin: 0 0 10px 0;'>⚠️ {len(missing_cols)} Column(s) Using Defaults</h4>
                    <p style='margin: 0; font-size: 0.9em;'>{', '.join(sorted(missing_cols))}</p>
                    <p style='margin: 5px 0 0 0; font-size: 0.85em;'>Predictions will work but may be less accurate.</p>
                </div>
            """, unsafe_allow_html=True)

    # Process data
    numeric_df = ensure_numeric(mapped_df)
    engineered = engineer_features(numeric_df)
    features = engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    model = load_model()
    preds = model.predict(features)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[:, 1]
    else:
        probs = np.full(len(preds), np.nan)

    output = numeric_df.copy()
    output["financial_health_prediction"] = np.where(preds == 1, "Healthy", "At Risk")
    output["probability_healthy"] = probs

    # Colorful success message
    st.markdown(f"""
        <div class="success-box" style='text-align: center; margin: 20px 0;'>
            <h2 style='margin: 0; color: white;'>✅ Prediction Complete!</h2>
            <p style='margin: 5px 0 0 0; color: white;'>Your financial health analysis is ready</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Summary metrics with colorful cards
    st.markdown('<div class="section-header">📈 Prediction Summary</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    healthy_pct = (preds == 1).mean() * 100
    at_risk_pct = (preds == 0).mean() * 100
    healthy_count = int((preds == 1).sum())
    at_risk_count = int((preds == 0).sum())
    total_count = len(preds)
    
    with col1:
        st.markdown(f"""
            <div style='background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                        padding: 20px; border-radius: 15px; text-align: center; color: white; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'>
                <h3 style='margin: 0; font-size: 0.9em; opacity: 0.9;'>✅ Healthy</h3>
                <h1 style='margin: 10px 0; font-size: 2.5em;'>{healthy_pct:.1f}%</h1>
                <p style='margin: 5px 0 0 0; font-size: 0.85em; opacity: 0.9;'>{healthy_count} companies</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div style='background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                        padding: 20px; border-radius: 15px; text-align: center; color: white; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'>
                <h3 style='margin: 0; font-size: 0.9em; opacity: 0.9;'>⚠️ At Risk</h3>
                <h1 style='margin: 10px 0; font-size: 2.5em;'>{at_risk_pct:.1f}%</h1>
                <p style='margin: 5px 0 0 0; font-size: 0.85em; opacity: 0.9;'>{at_risk_count} companies</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
            <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 20px; border-radius: 15px; text-align: center; color: white; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'>
                <h3 style='margin: 0; font-size: 0.9em; opacity: 0.9;'>📊 Total Companies</h3>
                <h1 style='margin: 10px 0; font-size: 2.5em;'>{total_count}</h1>
                <p style='margin: 5px 0 0 0; font-size: 0.85em; opacity: 0.9;'>Analyzed</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_prob = probs.mean() if not np.isnan(probs).all() else np.nan
        if not np.isnan(avg_prob):
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); 
                            padding: 20px; border-radius: 15px; text-align: center; color: white; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'>
                    <h3 style='margin: 0; font-size: 0.9em; opacity: 0.9;'>📈 Avg Confidence</h3>
                    <h1 style='margin: 10px 0; font-size: 2.5em;'>{avg_prob*100:.1f}%</h1>
                    <p style='margin: 5px 0 0 0; font-size: 0.85em; opacity: 0.9;'>Probability</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); 
                            padding: 20px; border-radius: 15px; text-align: center; color: white; box-shadow: 0 5px 15px rgba(0,0,0,0.2);'>
                    <h3 style='margin: 0; font-size: 0.9em; opacity: 0.9;'>📊 Analysis</h3>
                    <h1 style='margin: 10px 0; font-size: 2.5em;'>Complete</h1>
                    <p style='margin: 5px 0 0 0; font-size: 0.85em; opacity: 0.9;'>Ready</p>
                </div>
            """, unsafe_allow_html=True)
    
    # Data table with styling
    st.markdown('<div class="section-header">📋 Detailed Prediction Results</div>', unsafe_allow_html=True)
    
    # Ensure unique column names to avoid styling errors
    output_display = ensure_unique_columns(output)
    
    # Style the dataframe (only if columns exist and are unique)
    try:
        if 'financial_health_prediction' in output_display.columns and 'probability_healthy' in output_display.columns:
            styled_output = output_display.style.map(
                lambda x: 'background-color: #d4edda' if x == 'Healthy' else 'background-color: #f8d7da' if x == 'At Risk' else '',
                subset=['financial_health_prediction']
            ).background_gradient(subset=['probability_healthy'], cmap='RdYlGn')
            st.dataframe(styled_output, use_container_width=True)
        else:
            st.dataframe(output_display, use_container_width=True)
    except (ValueError, KeyError):
        # Fallback to unstyled dataframe if styling fails
        st.dataframe(output_display, use_container_width=True)

    # Add Key Insights Summary Section (Professional & Concise)
    st.markdown("""
        <div style='margin: 40px 0 20px 0;'>
            <hr style='border: none; height: 3px; background: linear-gradient(90deg, #667eea, #764ba2, #f093fb, #f5576c); border-radius: 10px;'>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header">💡 Key Financial Insights</div>', unsafe_allow_html=True)
    
    # Calculate aggregate insights
    healthy_companies = engineered[preds == 1]
    at_risk_companies = engineered[preds == 0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        if len(healthy_companies) > 0:
            st.markdown("""
                <div style='background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                            padding: 20px; border-radius: 10px; color: white; margin-bottom: 15px;'>
                    <h3 style='margin: 0 0 15px 0; color: white;'>✅ Healthy Companies Analysis</h3>
                </div>
            """, unsafe_allow_html=True)
            
            insights_healthy = []
            if 'debt_ratio' in healthy_companies.columns:
                avg_debt = healthy_companies['debt_ratio'].mean()
                insights_healthy.append(f"Average Debt Ratio: {avg_debt:.1%}")
            if 'operating_margin' in healthy_companies.columns:
                avg_margin = healthy_companies['operating_margin'].mean()
                insights_healthy.append(f"Average Operating Margin: {avg_margin:.1%}")
            if 'revenue_growth' in healthy_companies.columns:
                avg_growth = healthy_companies['revenue_growth'].mean()
                insights_healthy.append(f"Average Revenue Growth: {avg_growth:.1%}")
            
            for insight in insights_healthy:
                st.markdown(f"<p style='padding: 8px; margin: 5px 0; background: #f8f9fa; border-radius: 5px;'>{insight}</p>", unsafe_allow_html=True)
    
    with col2:
        if len(at_risk_companies) > 0:
            st.markdown("""
                <div style='background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                            padding: 20px; border-radius: 10px; color: white; margin-bottom: 15px;'>
                    <h3 style='margin: 0 0 15px 0; color: white;'>⚠️ At-Risk Companies Analysis</h3>
                </div>
            """, unsafe_allow_html=True)
            
            insights_risk = []
            if 'debt_ratio' in at_risk_companies.columns:
                avg_debt = at_risk_companies['debt_ratio'].mean()
                insights_risk.append(f"Average Debt Ratio: {avg_debt:.1%}")
            if 'operating_margin' in at_risk_companies.columns:
                avg_margin = at_risk_companies['operating_margin'].mean()
                insights_risk.append(f"Average Operating Margin: {avg_margin:.1%}")
            if 'revenue_growth' in at_risk_companies.columns:
                avg_growth = at_risk_companies['revenue_growth'].mean()
                insights_risk.append(f"Average Revenue Growth: {avg_growth:.1%}")
            
            for insight in insights_risk:
                st.markdown(f"<p style='padding: 8px; margin: 5px 0; background: #f8f9fa; border-radius: 5px;'>{insight}</p>", unsafe_allow_html=True)

    # Add Ratio Definitions Section
    st.markdown("""
        <div style='margin: 40px 0 20px 0;'>
            <hr style='border: none; height: 3px; background: linear-gradient(90deg, #667eea, #764ba2, #f093fb, #f5576c); border-radius: 10px;'>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header">📚 Financial Ratio Definitions & Formulas</div>', unsafe_allow_html=True)
    
    st.markdown("""
        <div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
                    padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
            <p style='margin: 0; color: #333; font-size: 1.05em;'>
                📖 Understanding the financial ratios used in this analysis. Each ratio provides insights into different aspects of financial health.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    ratio_defs = get_ratio_definitions()
    
    # Display each ratio definition in an expandable card
    for ratio_key, ratio_info in ratio_defs.items():
        with st.expander(f"📊 {ratio_info['name']}", expanded=False):
            st.markdown(f"""
                <div style='background: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 5px solid #667eea;'>
                    <h3 style='color: #667eea; margin-top: 0;'>{ratio_info['name']}</h3>
                </div>
            """, unsafe_allow_html=True)
            
            # Display formula using LaTeX
            st.markdown("**📐 Formula:**")
            st.latex(ratio_info['formula_latex'])
            
            # Also show text version for clarity
            st.markdown(f"""
                <div style='background: #e3f2fd; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #2196F3;'>
                    <p style='margin: 0; color: #1565C0; font-size: 1.1em;'><strong>In words:</strong> {ratio_info['formula_text']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <div style='background: #e8f4f8; padding: 15px; border-radius: 8px; margin: 15px 0;'>
                    <h4 style='margin: 0 0 10px 0; color: #004085;'>📝 Description:</h4>
                    <p style='margin: 0; color: #333; line-height: 1.6;'>{ratio_info['description']}</p>
                </div>
                
                <div style='background: #d4edda; padding: 15px; border-radius: 8px; margin: 15px 0; border-left: 4px solid #28a745;'>
                    <h4 style='margin: 0 0 10px 0; color: #155724;'>✅ Good Range:</h4>
                    <p style='margin: 0; color: #155724; font-weight: bold; font-size: 1.1em;'>{ratio_info['good_range']}</p>
                </div>
                
                <div style='background: #fff3cd; padding: 15px; border-radius: 8px; margin: 15px 0; border-left: 4px solid #ffc107;'>
                    <h4 style='margin: 0 0 10px 0; color: #856404;'>💡 Interpretation:</h4>
                    <p style='margin: 0; color: #856404; line-height: 1.6;'>{ratio_info['interpretation']}</p>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("""
        <div style='text-align: center; margin: 20px 0;'>
    """, unsafe_allow_html=True)
    
    st.download_button(
        "📥 Download Predictions (CSV)",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="financial_health_predictions.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary"
    )
    
    st.markdown("</div>", unsafe_allow_html=True)

    # Visualizations Section - Only Two Analysis Graphs
    st.markdown("""
        <div style='margin: 40px 0 20px 0;'>
            <hr style='border: none; height: 3px; background: linear-gradient(90deg, #667eea, #764ba2, #f093fb, #f5576c); border-radius: 10px;'>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="section-header" style='text-align: center; font-size: 2em; padding: 25px;'>
            📊 Financial Analysis
        </div>
    """, unsafe_allow_html=True)
    
    # Display only two graphs side by side
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📊 Prediction Distribution**")
        pie_fig = create_prediction_pie_chart(preds)
        st.pyplot(pie_fig)
        plt.close()
    
    with col2:
        st.markdown("**📈 Healthy vs At Risk Comparison**")
        comparison_fig = create_health_comparison_bar(engineered, preds)
        st.pyplot(comparison_fig)
        plt.close()

    st.markdown("""
        <div style='background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%); 
                    padding: 20px; border-radius: 10px; margin-top: 30px; border-left: 5px solid #667eea;'>
            <p style='margin: 0; color: #333; font-size: 1.05em;'>
                📌 <strong>Note:</strong> This is a prototype application for exploratory assessment. 
                Visualizations help identify patterns and relationships in financial data. 
                For production use, review feature engineering and document parsing.
            </p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()


