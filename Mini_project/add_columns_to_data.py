"""Add more financial columns to the existing dataset."""

import pandas as pd
import numpy as np
from pathlib import Path

# Read the existing data
input_file = Path("synthetic_financial_data_bukharii (1).csv")
output_file = Path("financial_data_filled.csv")

print(f"Reading data from {input_file}...")
df = pd.read_csv(input_file)

print(f"Original shape: {df.shape}")
print(f"Original columns: {list(df.columns)}")

# Add new financial columns with realistic relationships based on existing data
np.random.seed(42)

# Basic financial metrics - derived from existing columns with realistic relationships
# Net income is typically 60-85% of operating income (after taxes and interest)
tax_rate = 0.25  # Assume 25% tax rate
interest_expense = df['total_debt'] * 0.05  # Assume 5% interest rate on debt
df['net_income'] = (df['operating_income'] - interest_expense) * (1 - tax_rate)

# EBITDA is operating income + depreciation (typically 10-20% of operating income)
depreciation = df['total_assets'] * 0.05  # 5% depreciation on assets
df['ebitda'] = df['operating_income'] + depreciation

# Balance sheet items - maintain accounting relationships
# Current assets are typically 20-50% of total assets, but vary by industry
# Use operating margin as proxy for asset efficiency
asset_efficiency = df['operating_margin'] / df['operating_margin'].median()
df['current_assets'] = df['total_assets'] * (0.25 + 0.15 * asset_efficiency + np.random.normal(0, 0.05, len(df)))
df['current_assets'] = df['current_assets'].clip(lower=df['total_assets'] * 0.1, upper=df['total_assets'] * 0.6)

# Current liabilities relate to debt ratio - higher debt ratio = more current liabilities
df['current_liabilities'] = df['total_debt'] * (0.3 + 0.3 * df['debt_ratio'] + np.random.normal(0, 0.05, len(df)))
df['current_liabilities'] = df['current_liabilities'].clip(lower=df['total_debt'] * 0.2, upper=df['total_debt'] * 0.7)

# Cash is related to revenue and operating margin (healthy companies have more cash)
cash_ratio = 0.15 + 0.1 * (df['operating_margin'] / df['operating_margin'].median())
df['cash_and_equivalents'] = df['current_assets'] * cash_ratio.clip(0.05, 0.4)

# Accounts receivable relates to revenue (typically 10-30% of revenue, converted to asset ratio)
receivables_days = 30 + 30 * (1 - df['operating_margin'])  # Lower margin = longer collection
df['accounts_receivable'] = (df['revenue'] * receivables_days / 365) / df['current_assets'].median() * df['current_assets']
df['accounts_receivable'] = df['accounts_receivable'].clip(lower=df['current_assets'] * 0.1, upper=df['current_assets'] * 0.5)

# Inventory relates to COGS and operating efficiency
inventory_turnover = 6 + 4 * df['operating_margin']  # Higher margin = better turnover
df['inventory'] = (df['cost_of_goods_sold'] / inventory_turnover) / df['current_assets'].median() * df['current_assets']
df['inventory'] = df['inventory'].clip(lower=df['current_assets'] * 0.05, upper=df['current_assets'] * 0.4)

# Accounts payable relates to COGS and payment terms
payables_days = 45 + 15 * df['debt_ratio']  # Higher debt = longer payment terms
df['accounts_payable'] = (df['cost_of_goods_sold'] * payables_days / 365) / df['current_liabilities'].median() * df['current_liabilities']
df['accounts_payable'] = df['accounts_payable'].clip(lower=df['current_liabilities'] * 0.3, upper=df['current_liabilities'] * 0.8)

# Shareholders equity = assets - debt (accounting equation)
df['shareholders_equity'] = df['total_assets'] - df['total_debt']
df['shareholders_equity'] = df['shareholders_equity'].clip(lower=df['total_assets'] * 0.1)  # Minimum 10% equity

# Long term debt = total debt - current liabilities
df['long_term_debt'] = (df['total_debt'] - df['current_liabilities']).clip(lower=0)

# Financial ratios
df['current_ratio'] = np.where(
    df['current_liabilities'] != 0,
    df['current_assets'] / df['current_liabilities'],
    np.nan
)
df['quick_ratio'] = np.where(
    df['current_liabilities'] != 0,
    (df['current_assets'] - df['inventory']) / df['current_liabilities'],
    np.nan
)
df['return_on_assets'] = np.where(
    df['total_assets'] != 0,
    df['net_income'] / df['total_assets'],
    np.nan
)
df['return_on_equity'] = np.where(
    df['shareholders_equity'] > 0,
    df['net_income'] / df['shareholders_equity'],
    np.nan
)
df['asset_turnover'] = np.where(
    df['total_assets'] != 0,
    df['revenue'] / df['total_assets'],
    np.nan
)

# Working capital and cash flow - derived from actual relationships
df['working_capital'] = df['current_assets'] - df['current_liabilities']

# Free cash flow = Operating cash flow - Capital expenditures
# CapEx is typically 3-8% of total assets
capex = df['total_assets'] * (0.03 + 0.05 * (1 - df['debt_ratio']))  # Lower debt = more investment
operating_cash_flow = df['net_income'] + depreciation - (df['accounts_receivable'].diff().fillna(0)) + (df['accounts_payable'].diff().fillna(0))
df['free_cash_flow'] = operating_cash_flow - capex

# Cash flow from operations (simplified)
df['cash_flow_from_operations'] = df['net_income'] + depreciation - (df['accounts_receivable'] - df['accounts_receivable'].shift(1).fillna(df['accounts_receivable'])) + (df['accounts_payable'] - df['accounts_payable'].shift(1).fillna(df['accounts_payable']))
df['cash_flow_from_operations'] = df['cash_flow_from_operations'].fillna(df['net_income'] + depreciation)

# Profitability metrics
df['net_profit_margin'] = np.where(
    df['revenue'] != 0,
    df['net_income'] / df['revenue'],
    np.nan
)
df['ebitda_margin'] = np.where(
    df['revenue'] != 0,
    df['ebitda'] / df['revenue'],
    np.nan
)

# Efficiency ratios
df['inventory_turnover'] = np.where(
    df['inventory'] != 0,
    df['cost_of_goods_sold'] / df['inventory'],
    np.nan
)
df['receivables_turnover'] = np.where(
    df['accounts_receivable'] != 0,
    df['revenue'] / df['accounts_receivable'],
    np.nan
)
df['payables_turnover'] = np.where(
    df['accounts_payable'] != 0,
    df['cost_of_goods_sold'] / df['accounts_payable'],
    np.nan
)

# Leverage ratios
df['equity_ratio'] = np.where(
    df['total_assets'] != 0,
    df['shareholders_equity'] / df['total_assets'],
    np.nan
)
df['debt_to_equity'] = np.where(
    df['shareholders_equity'] > 0,
    df['total_debt'] / df['shareholders_equity'],
    np.nan
)
df['times_interest_earned'] = np.where(
    (df['total_debt'] * 0.05) != 0,  # Assuming 5% interest rate
    df['ebitda'] / (df['total_debt'] * 0.05),
    np.nan
)

# Additional operational metrics - need to create these before growth metrics
# Operating expenses = Revenue - COGS - Operating Income
df['operating_expenses'] = df['revenue'] - df['cost_of_goods_sold'] - df['operating_income']
df['operating_expenses'] = df['operating_expenses'].clip(lower=df['revenue'] * 0.05)

# Revenue per employee varies by industry and efficiency
# Higher operating margin = more efficient = higher revenue per employee
revenue_per_employee_base = 100000 + 50000 * df['operating_margin'] / df['operating_margin'].median()
df['revenue_per_employee'] = revenue_per_employee_base + np.random.normal(0, 20000, len(df))
df['revenue_per_employee'] = df['revenue_per_employee'].clip(lower=50000, upper=300000)

df['employee_count'] = (df['revenue'] / df['revenue_per_employee']).astype(int)
df['employee_count'] = df['employee_count'].clip(lower=1)

# R&D and S&M vary by industry and growth stage
# Higher growth companies invest more in R&D and marketing
growth_factor = (df['revenue_growth'] + 0.1).clip(0, 0.2) / 0.1
df['research_and_development'] = df['revenue'] * (0.03 + 0.08 * growth_factor + np.random.normal(0, 0.02, len(df)))
df['research_and_development'] = df['research_and_development'].clip(lower=df['revenue'] * 0.01, upper=df['revenue'] * 0.2)

df['sales_and_marketing'] = df['revenue'] * (0.08 + 0.12 * growth_factor + np.random.normal(0, 0.03, len(df)))
df['sales_and_marketing'] = df['sales_and_marketing'].clip(lower=df['revenue'] * 0.03, upper=df['revenue'] * 0.3)

# Growth metrics - related to revenue growth and financial health
# Asset growth correlates with revenue growth
df['asset_growth'] = df['revenue_growth'] * (0.8 + 0.4 * (1 - df['debt_ratio'])) + np.random.normal(0, 0.02, len(df))

# Equity growth = retained earnings / beginning equity
# Higher profitability = higher equity growth
retention_rate = 0.5 + 0.3 * df['operating_margin']  # Higher margin = more retention
df['equity_growth'] = (df['net_income'] * retention_rate) / df['shareholders_equity'].shift(1).fillna(df['shareholders_equity'])
df['equity_growth'] = df['equity_growth'].fillna(df['revenue_growth'] * 1.2)

# Net income growth typically amplifies revenue growth (operating leverage)
operating_leverage = 1.0 + 0.5 * (df['operating_expenses'] / df['revenue'])  # Higher fixed costs = more leverage
df['net_income_growth'] = df['revenue_growth'] * operating_leverage + np.random.normal(0, 0.05, len(df))

# Market/valuation metrics - based on financial health indicators
# Market cap relates to revenue, profitability, and growth
# Higher operating margin and growth = higher valuation multiple
valuation_multiple = 1.5 + 2.0 * df['operating_margin'] + 1.0 * (df['revenue_growth'] + 0.1).clip(0, 0.2)
df['market_cap'] = df['revenue'] * valuation_multiple

df['price_to_earnings'] = np.where(
    df['net_income'] > 0,
    df['market_cap'] / df['net_income'],
    np.nan
)
df['price_to_sales'] = np.where(
    df['revenue'] != 0,
    df['market_cap'] / df['revenue'],
    np.nan
)


# Fill any NaN values with reasonable defaults
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

print(f"\nNew shape: {df.shape}")
print(f"\nNew columns added:")
new_columns = [col for col in df.columns if col not in ['company_id', 'date', 'industry', 'region', 'company_size', 
                                                          'customer_tenure', 'revenue', 'cost_of_goods_sold', 
                                                          'operating_income', 'total_assets', 'total_debt', 
                                                          'revenue_growth', 'risk_score', 'churn', 'gross_profit', 
                                                          'operating_margin', 'debt_ratio', 'log_revenue', 
                                                          'some_other_features']]
print(f"Total new columns: {len(new_columns)}")
for col in new_columns:
    print(f"  - {col}")

# Save the updated dataframe
print(f"\nSaving updated data to {output_file}...")
df.to_csv(output_file, index=False)
print(f"✅ Successfully added {len(new_columns)} new columns to the dataset!")
print(f"📊 Total columns now: {len(df.columns)}")
print(f"📈 Total rows: {len(df)}")

