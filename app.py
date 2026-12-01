"""Retail Sales Analytics & Predictive Dashboard (Streamlit)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import filter_orders, load_customer_segments, load_orders
from src.models import (
    load_model_bundle,
    month_to_season,
    predict_order,
    simulate_discount_curve,
)

st.set_page_config(
    page_title="Retail Sales Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    """Render global filters in the sidebar and return the filtered dataframe."""
    st.sidebar.title("🛍️ Filters")
    years = sorted(df["Order Year"].unique().tolist())
    regions = sorted(df["Region"].unique().tolist())
    categories = sorted(df["Category"].unique().tolist())
    segments = sorted(df["Segment"].unique().tolist())

    selected_years = st.sidebar.multiselect("Order Year", years, default=years)
    selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
    selected_categories = st.sidebar.multiselect(
        "Category", categories, default=categories
    )
    selected_segments = st.sidebar.multiselect(
        "Customer Segment", segments, default=segments
    )

    if not (
        selected_years
        and selected_regions
        and selected_categories
        and selected_segments
    ):
        st.warning("Select at least one option in every sidebar filter to view data.")
        return df.iloc[0:0]

    filtered = filter_orders(
        df, selected_years, selected_regions, selected_categories, selected_segments
    )
    st.sidebar.markdown("---")
    st.sidebar.metric("Filtered Line Items", f"{len(filtered):,}")
    st.sidebar.metric("Unique Orders", f"{filtered['Order ID'].nunique():,}")
    return filtered


def render_executive_tab(df: pd.DataFrame) -> None:
    """Render high-level KPIs, monthly trends, and regional/category breakdowns."""
    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum()
    margin = (total_profit / total_sales * 100.0) if total_sales > 0 else 0.0
    total_orders = df["Order ID"].nunique()
    avg_order_value = total_sales / total_orders if total_orders > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Sales", f"${total_sales:,.0f}")
    c2.metric("Total Profit", f"${total_profit:,.0f}")
    c3.metric("Profit Margin", f"{margin:.1f}%")
    c4.metric("Total Orders", f"{total_orders:,}")
    c5.metric("Avg Order Value", f"${avg_order_value:,.2f}")

    monthly = (
        df.groupby("Order Year Month", as_index=False)[["Sales", "Profit"]]
        .sum()
        .sort_values("Order Year Month")
    )
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=monthly["Order Year Month"],
            y=monthly["Sales"],
            name="Sales",
            mode="lines+markers",
            line={"color": "#2563EB", "width": 2.5},
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=monthly["Order Year Month"],
            y=monthly["Profit"],
            name="Profit",
            mode="lines+markers",
            line={"color": "#10B981", "width": 2.5},
        )
    )
    fig_trend.update_layout(
        title="Monthly Sales & Profit Trend",
        xaxis_title="Month",
        yaxis_title="Amount ($)",
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(fig_trend, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        reg_df = (
            df.groupby("Region", as_index=False)[["Sales", "Profit"]]
            .sum()
            .sort_values("Sales", ascending=False)
        )
        fig_reg = px.bar(
            reg_df,
            x="Region",
            y=["Sales", "Profit"],
            barmode="group",
            title="Sales & Profit by Region",
            color_discrete_sequence=["#2563EB", "#10B981"],
        )
        st.plotly_chart(fig_reg, width="stretch")

    with col_right:
        cat_seg = df.groupby(["Category", "Segment"], as_index=False)["Sales"].sum()
        fig_cat = px.bar(
            cat_seg,
            x="Category",
            y="Sales",
            color="Segment",
            barmode="stack",
            title="Sales by Category & Customer Segment",
        )
        st.plotly_chart(fig_cat, width="stretch")


def render_sales_tab(df: pd.DataFrame) -> None:
    """Render state-level performance, shipping modes, and seasonality."""
    col1, col2 = st.columns(2)
    with col1:
        top_states = (
            df.groupby("State", as_index=False)[["Sales", "Profit"]]
            .sum()
            .sort_values("Sales", ascending=False)
            .head(15)
        )
        fig_states = px.bar(
            top_states.sort_values("Sales"),
            x="Sales",
            y="State",
            orientation="h",
            color="Profit",
            color_continuous_scale="RdYlGn",
            title="Top 15 States by Sales (Colored by Profit)",
            height=460,
        )
        st.plotly_chart(fig_states, width="stretch")

    with col2:
        ship_df = df.groupby("Ship Mode", as_index=False).agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Avg_Ship_Days=("Shipping Duration", "mean"),
            Orders=("Order ID", "nunique"),
        )
        fig_ship = px.bar(
            ship_df.sort_values("Sales", ascending=False),
            x="Ship Mode",
            y="Sales",
            color="Avg_Ship_Days",
            text="Orders",
            title="Sales & Order Count by Ship Mode",
            color_continuous_scale="Blues",
            height=460,
        )
        st.plotly_chart(fig_ship, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        season_df = (
            df.groupby("Season", as_index=False)[["Sales", "Profit"]]
            .sum()
            .sort_values("Sales", ascending=False)
        )
        fig_season = px.bar(
            season_df,
            x="Season",
            y=["Sales", "Profit"],
            barmode="group",
            title="Seasonal Sales & Profit Performance",
            color_discrete_sequence=["#2563EB", "#10B981"],
        )
        st.plotly_chart(fig_season, width="stretch")

    with col4:
        day_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        day_df = df.groupby("Order Day", as_index=False)["Sales"].sum()
        day_df["Order Day"] = pd.Categorical(
            day_df["Order Day"], categories=day_order, ordered=True
        )
        day_df = day_df.sort_values("Order Day")
        fig_day = px.line(
            day_df,
            x="Order Day",
            y="Sales",
            markers=True,
            title="Sales by Day of Week",
        )
        st.plotly_chart(fig_day, width="stretch")


def render_customer_tab(segments_df: pd.DataFrame) -> None:
    """Render RFM customer segmentation analytics."""
    st.caption(
        "Customer segments derived from RFM (Recency, Frequency, Monetary) clustering across 793 customers."
    )
    summary = (
        segments_df.groupby("Segment", as_index=False)
        .agg(
            Customers=("Customer ID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
        )
        .sort_values("Total_Revenue", ascending=False)
    )

    col1, col2 = st.columns([1, 1.4])
    with col1:
        fig_pie = px.pie(
            summary,
            names="Segment",
            values="Customers",
            hole=0.45,
            title="Customer Share by RFM Segment",
        )
        st.plotly_chart(fig_pie, width="stretch")

    with col2:
        fig_scatter = px.scatter(
            segments_df,
            x="Recency",
            y="Monetary",
            size="Frequency",
            color="Segment",
            hover_data=["Customer ID", "Frequency"],
            title="RFM Distribution: Recency vs Monetary Value (Size = Frequency)",
        )
        st.plotly_chart(fig_scatter, width="stretch")

    st.subheader("Segment Summary")
    st.dataframe(
        summary.style.format(
            {
                "Avg_Recency": "{:.1f} days",
                "Avg_Frequency": "{:.1f}",
                "Avg_Monetary": "${:,.2f}",
                "Total_Revenue": "${:,.2f}",
            }
        ),
        width="stretch",
    )


def render_product_tab(df: pd.DataFrame) -> None:
    """Render product sub-category profitability and discount impact insights."""
    sub_df = (
        df.groupby(["Category", "Sub-Category"], as_index=False)[["Sales", "Profit"]]
        .sum()
        .sort_values("Profit")
    )
    fig_sub = px.bar(
        sub_df,
        x="Profit",
        y="Sub-Category",
        color="Category",
        orientation="h",
        title="Total Profit by Product Sub-Category",
        height=480,
    )
    st.plotly_chart(fig_sub, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        disc_order = ["No Discount", "Low", "Medium", "High"]
        disc_df = df.groupby("Discount Category", as_index=False).agg(
            Avg_Profit=("Profit", "mean"),
            Avg_Margin=("Profit Margin", "mean"),
            Orders=("Order ID", "count"),
        )
        disc_df["Discount Category"] = pd.Categorical(
            disc_df["Discount Category"], categories=disc_order, ordered=True
        )
        disc_df = disc_df.sort_values("Discount Category")
        fig_disc = px.bar(
            disc_df,
            x="Discount Category",
            y="Avg_Profit",
            color="Avg_Margin",
            color_continuous_scale="RdYlGn",
            title="Impact of Discount Level on Average Profit",
        )
        st.plotly_chart(fig_disc, width="stretch")

    with col2:
        top_products = (
            df.groupby("Product Name", as_index=False)[["Sales", "Profit"]]
            .sum()
            .sort_values("Profit", ascending=False)
            .head(10)
        )
        st.subheader("Top 10 Most Profitable Products")
        st.dataframe(
            top_products.style.format({"Sales": "${:,.2f}", "Profit": "${:,.2f}"}),
            width="stretch",
            height=360,
        )


def render_ml_tab(full_df: pd.DataFrame) -> None:
    """Render interactive Sales & Profit prediction and discount simulator."""
    bundle = load_model_bundle(full_df)

    st.markdown(
        "Configure an order below to predict expected **Sales**, **Profit**, and **Profit Margin**."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        categories = sorted(full_df["Category"].unique().tolist())
        category = st.selectbox("Category", categories)
        sub_cats = sorted(
            full_df.loc[full_df["Category"] == category, "Sub-Category"]
            .unique()
            .tolist()
        )
        sub_category = st.selectbox("Sub-Category", sub_cats)
        segment = st.selectbox(
            "Customer Segment", sorted(full_df["Segment"].unique().tolist())
        )
        ship_mode = st.selectbox(
            "Ship Mode", sorted(full_df["Ship Mode"].unique().tolist())
        )

    with col2:
        regions = sorted(full_df["Region"].unique().tolist())
        region = st.selectbox("Region", regions)
        states = sorted(
            full_df.loc[full_df["Region"] == region, "State"].unique().tolist()
        )
        state = st.selectbox("State", states)
        order_month = st.slider("Order Month", min_value=1, max_value=12, value=11)
        shipping_duration = st.slider(
            "Shipping Duration (Days)", min_value=0, max_value=7, value=4
        )

    with col3:
        quantity = st.number_input("Quantity", min_value=1, max_value=20, value=3)
        discount_pct = st.slider("Discount (%)", min_value=0, max_value=80, value=10, step=5)

    features = {
        "Ship Mode": ship_mode,
        "Segment": segment,
        "Region": region,
        "State": state,
        "Category": category,
        "Sub-Category": sub_category,
        "Season": month_to_season(order_month),
        "Quantity": int(quantity),
        "Discount": discount_pct / 100.0,
        "Order Month": int(order_month),
        "Order Quarter": (order_month - 1) // 3 + 1,
        "Shipping Duration": int(shipping_duration),
    }

    prediction = predict_order(bundle, features)

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Sales", f"${prediction['sales']:,.2f}")
    m2.metric(
        "Predicted Profit",
        f"${prediction['profit']:,.2f}",
        delta="Profitable" if prediction["profit"] >= 0 else "Loss Risk",
        delta_color="normal" if prediction["profit"] >= 0 else "inverse",
    )
    m3.metric("Estimated Margin", f"{prediction['margin_pct']:.1f}%")

    sim_df = simulate_discount_curve(bundle, features)
    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Scatter(
            x=sim_df["Discount (%)"],
            y=sim_df["Predicted Profit ($)"],
            name="Predicted Profit ($)",
            mode="lines+markers",
            line={"color": "#10B981", "width": 2.5},
        )
    )
    fig_sim.add_hline(y=0, line_dash="dash", line_color="#EF4444")
    fig_sim.update_layout(
        title="Discount Sensitivity Analysis (Predicted Profit vs Discount %)",
        xaxis_title="Discount (%)",
        yaxis_title="Predicted Profit ($)",
        height=340,
    )
    st.plotly_chart(fig_sim, width="stretch")

    with st.expander("Model Performance (20% Holdout Test Set)"):
        s_m = bundle.metrics["sales"]
        p_m = bundle.metrics["profit"]
        st.write(
            f"**Sales Model** — R²: `{s_m['r2']:.3f}` | MAE: `${s_m['mae']:,.2f}` | RMSE: `${s_m['rmse']:,.2f}`"
        )
        st.write(
            f"**Profit Model** — R²: `{p_m['r2']:.3f}` | MAE: `${p_m['mae']:,.2f}` | RMSE: `${p_m['rmse']:,.2f}`"
        )


def main() -> None:
    """Run the Retail Sales Analytics Streamlit app."""
    st.title("🛍️ Retail Sales Analytics & ML Dashboard")
    st.caption(
        "Interactive analytics, RFM customer segmentation, and machine learning predictions on Superstore retail data."
    )

    orders_df = load_orders()
    segments_df = load_customer_segments()
    filtered_df = render_sidebar(orders_df)

    if filtered_df.empty:
        return

    tab_exec, tab_sales, tab_cust, tab_prod, tab_ml = st.tabs(
        [
            "📊 Executive Overview",
            "🚚 Sales & Shipping",
            "👥 Customer RFM",
            "📦 Product & Discounts",
            "🤖 ML Predictor",
        ]
    )

    with tab_exec:
        render_executive_tab(filtered_df)
    with tab_sales:
        render_sales_tab(filtered_df)
    with tab_cust:
        render_customer_tab(segments_df)
    with tab_prod:
        render_product_tab(filtered_df)
    with tab_ml:
        render_ml_tab(orders_df)


if __name__ == "__main__":
    main()
