# CodeAlpha_LoanWise

Completed as part of the **CodeAlpha Machine Learning Internship** (Task 1: Credit Scoring Model).

**LoanWise** predicts the chance that a borrower will default, turns it into an **Approve / Review / Reject** decision, gives tips to improve, and includes an EMI planner.

## Live Demo
[Try LoanWise](YOUR_APP_LINK)

## Data (real data, UCI repository)
Default of Credit Card Clients: 30,000 customers, 23 original features.

## What it does
- Feature engineering: card utilization, payment ratio, months delayed, average bill and average payment
- Handles class imbalance with balanced class weights
- Compares Logistic Regression, Decision Tree and Random Forest
- Evaluates with Precision, Recall, F1-Score and ROC-AUC, with ROC curves and a confusion matrix
- Decision card (Approve / Review / Reject) with default risk percentage
