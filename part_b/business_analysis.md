# Part B: Business Case Analysis

## Scenario: Promotion Effectiveness at a Fashion Retail Chain

The retailer wants to decide which promotion should be deployed in each store each month to maximise the number of items sold. The stores differ by location type, size, customer demographics, competition, and seasonal demand, so the analysis should focus not only on which promotion performs best overall, but also on which promotion works best under specific store and month conditions.

---

## B1. Problem Formulation

### B1(a). Machine Learning Problem Formulation

This can be formulated as a supervised machine learning problem where the model predicts the expected number of items sold for a given store, month, and promotion combination.

The target variable is:

- `items_sold`: the number of units sold by a store in a given month under a specific promotion.

Candidate input features include:

| Feature Category | Example Features |
|---|---|
| Store attributes | store ID, store size, location type, monthly footfall, competition density |
| Promotion details | promotion type, discount depth, promotion duration, product category promoted |
| Calendar features | month, quarter, weekend share, festival flag, holiday season indicator |
| Customer demographics | average income level, age group mix, loyalty membership share |
| Historical performance | prior month items sold, same month last year sales volume, rolling 3-month average sales |

This is primarily a supervised regression problem because the target variable, `items_sold`, is a continuous numeric outcome. The model estimates expected sales volume for each store-promotion-month combination. Once the model predicts expected items sold for each possible promotion, the business can choose the promotion with the highest predicted volume for each store and month.

It could also be converted into a recommendation or optimization problem after prediction, but the core modelling task is regression.

---

### B1(b). Why Items Sold Is a Better Target Than Revenue

Using `items_sold` is more reliable than total sales revenue for this specific problem because the objective is to measure promotion effectiveness in terms of sales volume. Revenue can be distorted by price changes, discount depth, product mix, and premium versus low-priced items. For example, a flat discount may reduce revenue per item while increasing the number of items sold. If the model uses revenue as the target, it may incorrectly penalize promotions that are effective at increasing volume but temporarily lower average selling price.

Items sold is a cleaner target because it directly measures customer purchase response to promotions. It captures whether a promotion actually moved more products, independent of pricing differences across categories or stores.

The broader principle is that the target variable in a real-world ML project must match the business decision being optimized. A technically available metric is not always the right modelling target. The target should be aligned with the action the company wants to take and should avoid unnecessary noise or confounding factors.

---

### B1(c). Alternative Modelling Strategy to One Global Model

Instead of using one single global model across all 50 stores, I would use a segmented or hierarchical modelling strategy.

One practical approach is to build separate models by store segment, such as:

- Urban stores
- Semi-urban stores
- Rural stores
- Large-format stores
- Small-format stores
- High-competition stores
- Low-competition stores

This accounts for the fact that different store types may respond differently to the same promotion. For example, BOGO may work well in high-footfall urban stores, while loyalty points may be more effective in stores with a high share of repeat customers.

Another strong approach is to use a global model but include interaction features, such as:

- `promotion_type × location_type`
- `promotion_type × store_size`
- `promotion_type × competition_density`
- `promotion_type × month`

This allows the model to learn different promotion effects across different contexts while still benefiting from the full dataset. If the dataset is not large enough to train many separate models, a global model with interaction terms may be more stable.

The best strategy would likely be a hybrid approach: start with one global model that includes store and promotion interaction features, then compare its performance against segmented models by location type or store size.

---

## B2. Data and EDA Strategy

### B2(a). Joining the Tables and Final Dataset Grain

The raw data comes from four separate tables:

1. Transactions table
2. Store attributes table
3. Promotion details table
4. Calendar table

The tables should be joined as follows:

| Table | Join Key | Purpose |
|---|---|---|
| Transactions | `store_id`, `transaction_date`, possibly `promotion_id` | Provides sales activity and items sold |
| Store attributes | `store_id` | Adds store size, location type, footfall, competition density, demographics |
| Promotion details | `promotion_id` or `promotion_type` | Adds promotion type, discount details, category focus, duration |
| Calendar | `transaction_date` | Adds month, weekend flag, festival flag, holiday indicators |

The final modelling dataset should be at a monthly store-promotion grain.

One row should represent:

> One store in one month under one promotion type.

Before modelling, I would aggregate transaction-level data to this grain. Useful aggregations would include:

| Aggregated Field | Example Calculation |
|---|---|
| Total items sold | Sum of `items_sold` for store-month-promotion |
| Total transactions | Count of transactions |
| Average basket size | Average items per transaction |
| Monthly footfall | Sum or average monthly footfall |
| Promotion days | Number of days the promotion was active |
| Weekend transaction share | % of transactions on weekends |
| Festival period flag | Whether the month included a festival period |
| Prior month sales volume | Lagged items sold by store |
| Rolling sales average | 3-month rolling average items sold |

This final dataset would allow the model to learn how promotion effectiveness varies by store characteristics, timing, and historical demand.

---

### B2(b). EDA Before Modelling

Before building the model, I would perform the following exploratory analyses:

| EDA Analysis | What I Would Look For | How It Influences Modelling |
|---|---|---|
| Items sold by promotion type | Which promotions have the highest average and median sales volume | Helps identify strong baseline promotions and whether promotion type is predictive |
| Items sold by location type and promotion | Whether urban, semi-urban, and rural stores respond differently to promotions | Supports segmented models or promotion-location interaction features |
| Monthly trend of items sold | Seasonality, festival spikes, year-end effects, or demand drops | Helps create month, festival, quarter, and lag features |
| Correlation heatmap | Relationships between footfall, competition density, basket size, and items sold | Helps identify useful numeric predictors and multicollinearity risk |
| Boxplot of items sold by store size | Whether larger stores consistently sell more items or have wider variation | Helps include store size and possibly normalize by footfall |
| Promotion performance by competition density | Whether certain promotions work better in high-competition markets | Supports interaction features between promotion and competition density |
| Outlier analysis | Stores or months with unusually high or low sales | Helps decide whether to cap outliers, investigate data quality, or add event flags |

These EDA findings would guide feature engineering. For example, if December sales are consistently higher, I would include month and holiday season features. If Flat Discount performs differently in urban versus rural stores, I would include interaction terms or consider separate models by location type.

---

### B2(c). Handling Promotion Imbalance

If 80% of transactions occurred without any promotion, the model may become biased toward non-promotion behavior. It may learn normal sales patterns very well but fail to estimate the true incremental impact of each promotion. This can lead to weak recommendations because the model has fewer examples of promoted transactions, especially for less common promotion types.

To address this, I would:

- Check the distribution of each promotion type, not just promotion versus no promotion.
- Use stratified sampling where possible to ensure each promotion type appears in training and testing.
- Evaluate model performance separately for promoted and non-promoted observations.
- Consider weighting promotion observations more heavily during training.
- Create uplift-style features or compare promoted periods against similar non-promoted periods.
- Avoid judging the model only on overall error, because strong performance on the majority non-promotion class could hide poor performance on promotion cases.

The main goal is to make sure the model can learn the effect of promotions, not just the usual baseline demand of each store.

---

## B3. Model Evaluation and Deployment

### B3(a). Train-Test Split and Evaluation Metrics

The dataset contains monthly store-level data across three years for 50 stores. Since this is time-ordered data, I would use a temporal train-test split instead of a random split.

A suitable split would be:

- Training set: first 30 months
- Validation set: next 3 months, if needed for model tuning
- Test set: final 3 to 6 months

For example, if the data covers January 2021 to December 2023, I would train on January 2021 to June 2023 and test on July 2023 to December 2023.

A random split is inappropriate because it can cause data leakage. Future months may contain seasonal patterns, demand trends, or promotion effects that would not have been known at the time of prediction. If future observations are mixed into training, the model may appear more accurate than it would be in real deployment.

I would use the following evaluation metrics:

| Metric | Interpretation |
|---|---|
| RMSE | Penalizes large prediction errors more heavily. Useful when large misses in demand forecasts are costly. |
| MAE | Average absolute error in items sold. Easy for business teams to understand. |
| MAPE or WMAPE | Shows error as a percentage of actual sales volume, useful for comparing across stores of different sizes. |
| Ranking accuracy / top promotion hit rate | Measures whether the model correctly identifies the best or near-best promotion, which is directly relevant to the recommendation use case. |

For this business problem, MAE and WMAPE would be especially useful for communicating forecast accuracy, while ranking-based metrics would be important because the final business decision is choosing the best promotion, not just predicting sales volume accurately.

---

### B3(b). Explaining Different Recommendations for the Same Store

If the model recommends Loyalty Points Bonus for Store 12 in December and Flat Discount for Store 12 in March, I would investigate the decision using feature importance and local explanation methods.

First, I would check the most important global features in the model. These might include:

- Month
- Promotion type
- Festival flag
- Store size
- Competition density
- Historical sales volume
- Customer loyalty share
- Weekend share

Then, I would look at Store 12 specifically in December versus March. The model may recommend different promotions because December has different demand drivers than March. For example:

| Factor | December | March |
|---|---|---|
| Seasonality | Holiday and festive shopping period | More normal demand month |
| Customer behavior | Higher gifting and repeat purchases | More price-sensitive buying |
| Promotion effect | Loyalty points may encourage repeat festive purchases | Flat discounts may be needed to stimulate demand |
| Basket size | Potentially higher | Potentially lower |

To communicate this to the marketing team, I would explain that the model is not treating Store 12 as static. It is considering both the store profile and the monthly context. The recommendation changes because the drivers of customer behavior change across months.

I would present a simple explanation such as:

> For Store 12 in December, the model gives higher weight to festival season, higher expected footfall, and loyalty-driven repeat purchases, so Loyalty Points Bonus is expected to perform better. In March, those seasonal loyalty effects are weaker, and the model expects customers to respond more strongly to direct price incentives, making Flat Discount the better recommendation.

If the model is tree-based, I would also use SHAP values or similar local explanation tools to show which features pushed the prediction higher or lower for each promotion option.

---

### B3(c). End-to-End Deployment and Monitoring Process

The trained model should generate recommendations at the start of every month for all 50 stores without being retrained each time.

The deployment process would include the following steps:

1. Save the trained model pipeline

The full preprocessing and modelling pipeline should be saved using `joblib` or `pickle`. It is important to save the entire pipeline, not just the model, because the pipeline includes encoding, scaling, and feature transformations.

Example:

```python
import joblib
joblib.dump(model_pipeline, "promotion_recommendation_model.pkl")
```

2. Prepare new monthly input data

At the start of each month, create a scoring dataset with one row for each possible store-promotion combination. Since there are 50 stores and 5 promotion types, the monthly scoring dataset would have 250 rows.

Each row would include:

- Store attributes
- Month and calendar features
- Expected festival/weekend indicators
- Competition density
- Recent historical sales features
- One candidate promotion type

3. Generate predictions

Load the saved pipeline and predict expected `items_sold` for each store-promotion combination.

For each store, select the promotion with the highest predicted number of items sold.

Example output:

| Store | Recommended Promotion | Predicted Items Sold |
|---|---|---|
| Store 1 | Flat Discount | 12,500 |
| Store 2 | Loyalty Points Bonus | 8,900 |
| Store 3 | BOGO | 10,300 |

4. Share recommendations with marketing

The final output should be delivered as a dashboard or monthly recommendation file showing:

- Store ID
- Recommended promotion
- Predicted items sold
- Expected uplift versus baseline or no-promotion scenario
- Key explanation drivers

5. Monitor model performance

After the month ends, actual sales volume should be compared against predicted sales volume. Monitoring should include:

| Monitoring Area | What to Track |
|---|---|
| Prediction error | RMSE, MAE, WMAPE by month |
| Store-level accuracy | Whether certain stores have consistently high error |
| Promotion-level accuracy | Whether the model overestimates or underestimates specific promotions |
| Data drift | Changes in footfall, competition, basket size, or customer behavior |
| Recommendation performance | Whether recommended promotions outperform alternatives or historical baselines |

6. Define retraining triggers

Retraining should be considered when:

- Forecast error exceeds an agreed threshold for multiple months.
- Promotion behavior changes due to market conditions.
- New stores, new promotions, or new customer segments are introduced.
- Data drift is detected in key features such as footfall, competition density, or average basket size.
- The model consistently underperforms for certain store types or promotion types.

The goal is to keep the model stable enough for monthly deployment but monitored closely enough to detect when its recommendations are no longer reliable.

---

## Conclusion

This business problem should be approached as a supervised regression and recommendation problem. The model should predict expected items sold for each store-promotion-month combination, then recommend the promotion with the highest expected sales volume. The modelling strategy should account for store differences, seasonality, promotion imbalance, and changing customer behavior over time. A successful deployment would combine accurate forecasting, explainable recommendations, and ongoing performance monitoring.
