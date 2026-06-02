import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
import os

sns.set_theme()
plt.style.use("ggplot")

# Put your exact filename here
CSV_FILE = "./stock_data.csv"

# Verify file exists at startup
if not os.path.exists(CSV_FILE):
    print(f"ERROR: {CSV_FILE} not found!")
else:
    print(f"Found dataset: {CSV_FILE}")


def get_dataframe():
    return pd.read_csv(CSV_FILE)


def load_dataset():
    try:
        df = get_dataframe()

        status = (
            f"✅ Dataset Loaded Successfully\n\n"
            f"Rows: {df.shape[0]}\n"
            f"Columns: {df.shape[1]}"
        )

        return status, df.head(10)

    except Exception as e:
        return f"❌ Error: {str(e)}", pd.DataFrame()


def dataset_info():
    try:
        df = get_dataframe()

        info = f"""
Rows: {df.shape[0]}
Columns: {df.shape[1]}

Column Names:
{list(df.columns)}

Missing Values:
{df.isnull().sum().to_string()}

Data Types:
{df.dtypes.to_string()}
"""

        return info

    except Exception as e:
        return f"Error: {str(e)}"


def correlation_heatmap():
    try:
        df = get_dataframe()

        numeric_cols = df.select_dtypes(include=np.number)

        if numeric_cols.shape[1] < 2:
            raise ValueError("Not enough numeric columns.")

        fig, ax = plt.subplots(figsize=(12, 6))

        sns.heatmap(
            numeric_cols.corr(),
            cmap="coolwarm",
            annot=True,
            fmt=".2f",
            ax=ax
        )

        ax.set_title("Correlation Heatmap")

        return fig

    except Exception as e:
        print("Heatmap Error:", e)
        return None


def stock_price_plot():
    try:
        df = get_dataframe()

        price_col = None

        possible_cols = [
            "Close",
            "close",
            "Adj Close",
            "adj close",
            "Price",
            "price"
        ]

        for col in possible_cols:
            if col in df.columns:
                price_col = col
                break

        if price_col is None:
            raise ValueError(
                f"No stock price column found.\nAvailable columns:\n{df.columns.tolist()}"
            )

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(df[price_col])

        ax.set_title("Stock Price Trend")
        ax.set_xlabel("Index")
        ax.set_ylabel(price_col)

        return fig

    except Exception as e:
        print("Stock Plot Error:", e)
        return None


def moving_average_plot():
    try:
        df = get_dataframe()

        price_col = None

        possible_cols = [
            "Close",
            "close",
            "Adj Close",
            "adj close",
            "Price",
            "price"
        ]

        for col in possible_cols:
            if col in df.columns:
                price_col = col
                break

        if price_col is None:
            raise ValueError("No price column found.")

        df["MA20"] = df[price_col].rolling(20).mean()
        df["MA50"] = df[price_col].rolling(50).mean()

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(df[price_col], label="Price")
        ax.plot(df["MA20"], label="20-Day MA")
        ax.plot(df["MA50"], label="50-Day MA")

        ax.legend()
        ax.set_title("Moving Average Analysis")

        return fig

    except Exception as e:
        print("MA Error:", e)
        return None


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 📈 Stock Market Analysis Dashboard
        
        Analyze stock market data directly from your CSV dataset.
        """
    )

    with gr.Row():
        load_btn = gr.Button("Load Dataset")

    status = gr.Textbox(label="Status")

    preview = gr.Dataframe(
        label="Dataset Preview",
        interactive=False
    )

    load_btn.click(
        fn=load_dataset,
        outputs=[status, preview]
    )

    gr.Markdown("## Dataset Information")

    info_btn = gr.Button("Show Dataset Info")

    info_output = gr.Textbox(
        lines=15,
        label="Information"
    )

    info_btn.click(
        fn=dataset_info,
        outputs=info_output
    )

    gr.Markdown("## Visualizations")

    with gr.Row():
        heatmap_btn = gr.Button("Correlation Heatmap")
        stock_btn = gr.Button("Stock Trend")
        ma_btn = gr.Button("Moving Average")

    heatmap_plot = gr.Plot(label="Heatmap")
    stock_plot = gr.Plot(label="Stock Trend")
    ma_plot = gr.Plot(label="Moving Average")

    heatmap_btn.click(
        fn=correlation_heatmap,
        outputs=heatmap_plot
    )

    stock_btn.click(
        fn=stock_price_plot,
        outputs=stock_plot
    )

    ma_btn.click(
        fn=moving_average_plot,
        outputs=ma_plot
    )

# Important for Hugging Face Spaces
if __name__ == "__main__":
    demo.launch()