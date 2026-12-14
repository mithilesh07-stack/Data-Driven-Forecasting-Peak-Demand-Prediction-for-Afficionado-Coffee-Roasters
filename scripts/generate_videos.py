"""Generate Project Explanation and Internship Experience videos with AI voiceover."""

from __future__ import annotations

import asyncio
from pathlib import Path
import textwrap

import edge_tts
import matplotlib.pyplot as plt
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VIDEO_DIR = BASE_DIR / "videos"
TEMP_DIR = VIDEO_DIR / "_tmp"

VOICE = "en-US-AndrewNeural"
WIDTH, HEIGHT = 1280, 720


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def create_chart_images() -> dict[str, Path]:
    """Render real charts from processed data for video slides."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Path] = {}

    daily = pd.read_parquet(PROCESSED_DIR / "daily_store.parquet")
    futures = pd.read_parquet(PROCESSED_DIR / "future_forecasts.parquet")
    kpis = pd.read_parquet(PROCESSED_DIR / "kpis.parquet")
    heatmap = pd.read_parquet(PROCESSED_DIR / "hourly_heatmap.parquet")

    # 1. Forecast chart (Astoria Revenue)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    h = daily[daily["store_location"] == "Astoria"].tail(30)
    f = futures[(futures["store_location"] == "Astoria") & (futures["target"] == "revenue")].head(14)
    ax.plot(h["transaction_date"], h["revenue"], label="Historical Actual", color="#4B2E2B", lw=2)
    ax.plot(f["date"], f["Exponential Smoothing"], label="14-Day Forecast", color="#D97706", lw=2.5, ls="--")
    ax.fill_between(f["date"], f["ci_lower"], f["ci_upper"], color="#D97706", alpha=0.2, label="95% CI")
    ax.set_title("Astoria Store — 14-Day Revenue Forecast ($)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.xticks(rotation=25, fontsize=8)
    plt.tight_layout()
    p1 = TEMP_DIR / "chart_forecast.png"
    fig.savefig(p1)
    plt.close(fig)
    charts["forecast"] = p1

    # 2. Hourly Heatmap (Lower Manhattan)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    hm = heatmap[heatmap["store_location"] == "Lower Manhattan"].pivot(
        index="day_of_week", columns="hour", values="avg_revenue"
    )
    im = ax.imshow(hm.values, cmap="YlOrBr", aspect="auto")
    ax.set_yticks(range(7))
    ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=9)
    ax.set_xlabel("Hour of Day", fontsize=10)
    ax.set_title("Lower Manhattan — Hourly Demand Heatmap ($)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    p2 = TEMP_DIR / "chart_heatmap.png"
    fig.savefig(p2)
    plt.close(fig)
    charts["heatmap"] = p2

    # 3. KPI Bar Chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    rev_kpis = kpis[kpis["target"] == "revenue"]
    x = range(len(rev_kpis))
    ax.bar([i - 0.18 for i in x], rev_kpis["Forecast_Accuracy_Pct"], width=0.35, label="Forecast Accuracy (%)", color="#4B2E2B")
    ax.bar([i + 0.18 for i in x], rev_kpis["Peak_Demand_Capture_Pct"], width=0.35, label="Peak Capture (%)", color="#D97706")
    ax.set_xticks(list(x))
    ax.set_xticklabels(rev_kpis["store_location"], fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("Store-Level Revenue Forecasting KPIs (%)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    p3 = TEMP_DIR / "chart_kpis.png"
    fig.savefig(p3)
    plt.close(fig)
    charts["kpis"] = p3

    return charts


def render_slide(
    idx: int,
    title: str,
    bullets: list[str],
    chart_path: Path | None = None,
    subtitle: str = "Afficionado Coffee Roasters | Demand Forecasting",
) -> Path:
    """Render a 1280x720 presentation slide."""
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(250, 246, 241))
    draw = ImageDraw.Draw(img)

    # Top header bar
    draw.rectangle([0, 0, WIDTH, 92], fill=(75, 46, 43))
    draw.rectangle([0, 92, WIDTH, 98], fill=(217, 119, 6))

    f_sub = get_font(18, bold=False)
    f_title = get_font(34, bold=True)
    f_bullet = get_font(23, bold=False)

    draw.text((48, 16), subtitle, fill=(245, 210, 160), font=f_sub)
    draw.text((48, 42), title, fill=(255, 255, 255), font=f_title)

    text_width = 38 if chart_path else 68
    y = 145
    for b in bullets:
        wrapped = textwrap.wrap(b, width=text_width)
        for line_i, line in enumerate(wrapped):
            prefix = "•  " if line_i == 0 else "   "
            draw.text((52, y), f"{prefix}{line}", fill=(40, 30, 25), font=f_bullet)
            y += 34
        y += 18

    if chart_path and chart_path.exists():
        chart = Image.open(chart_path).convert("RGB")
        chart.thumbnail((660, 480))
        img.paste(chart, (WIDTH - chart.width - 40, 145))

    # Footer
    draw.text((48, HEIGHT - 40), "Unified Mentor Data Science Project", fill=(120, 100, 90), font=f_sub)

    out_path = TEMP_DIR / f"slide_{idx:02d}.png"
    img.save(out_path)
    return out_path


async def synthesize_audio(text: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(str(out_path))


async def build_video(slides_spec: list[tuple[str, list[str], Path | None, str]], out_mp4: Path, prefix: str) -> None:
    clips = []
    for i, (title, bullets, chart, narration) in enumerate(slides_spec, start=1):
        img_path = render_slide(i, title, bullets, chart)
        audio_path = TEMP_DIR / f"{prefix}_audio_{i:02d}.mp3"
        await synthesize_audio(narration, audio_path)

        audio_clip = AudioFileClip(str(audio_path))
        img_clip = ImageClip(str(img_path)).with_duration(audio_clip.duration + 0.4).with_audio(audio_clip)
        clips.append(img_clip)

    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(str(out_mp4), fps=24, codec="libx264", audio_codec="aac", logger=None)
    final.close()
    for c in clips:
        c.close()


async def main() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    charts = create_chart_images()

    project_slides = [
        (
            "Data-Driven Forecasting & Peak Demand Prediction",
            [
                "Client: Afficionado Coffee Roasters",
                "149,116 point-of-sale transactions across 2025",
                "3 NYC-area stores: Astoria, Hell's Kitchen, Lower Manhattan",
                "Goal: Proactive inventory, staffing, and peak rush-hour planning",
            ],
            None,
            "Welcome to my project walkthrough for Afficionado Coffee Roasters: Data-Driven Forecasting and Peak Demand Prediction. Using 149,116 retail transactions across Astoria, Hell's Kitchen, and Lower Manhattan, this system replaces reactive intuition with store-level predictive intelligence.",
        ),
        (
            "Pipeline & Feature Engineering",
            [
                "Continuous Hour x Store & Day x Store time series",
                "Lag features: t-1, t-7, t-24, and t-168 hours",
                "Rolling 3-day & 7-day averages + calendar indicators",
                "Strict chronological split (14-day holdout, no data leakage)",
            ],
            charts["forecast"],
            "First, our Python pipeline reconstructs continuous hourly and daily time series per store. We engineer lag features, rolling averages, and calendar indicators, then evaluate models on a strict 14-day chronological holdout with 95 percent prediction intervals.",
        ),
        (
            "5 Forecasting Models & Store KPIs",
            [
                "Benchmarked: Naive, Moving Average, Holt-Winters, SARIMA, Gradient Boosting",
                "Astoria: 91.2% Revenue Accuracy (Exponential Smoothing)",
                "Lower Manhattan: 87.5% Accuracy; Hell's Kitchen: 83.1% Accuracy",
                "Peak Demand Capture Rate: 88% to 92.5% across all stores",
            ],
            charts["kpis"],
            "We benchmarked five models per store: Naive, Moving Average, Holt-Winters Exponential Smoothing, SARIMA, and Gradient Boosting. Across all three locations, our models achieve 83 to 91 percent forecast accuracy and capture up to 92.5 percent of rush-hour demand peaks.",
        ),
        (
            "Hourly Peak Heatmaps & Streamlit Dashboard",
            [
                "Identifies 7:00 AM - 10:00 AM commuter surges by day of week",
                "Interactive Streamlit app with 1-30 day horizon slider",
                "Revenue vs. Quantity toggle & 95% Confidence Intervals",
                "Built with Python, Scikit-Learn, Statsmodels, Plotly, and Streamlit",
            ],
            charts["heatmap"],
            "Finally, the live Streamlit dashboard lets store managers explore 1 to 30 day forecasts, toggle between revenue and unit quantity, compare models, and view hourly demand heatmaps to schedule barista shifts ahead of morning rushes. Thank you for watching.",
        ),
    ]

    internship_slides = [
        (
            "Unified Mentor Internship Experience",
            [
                "Project: Afficionado Coffee Roasters Demand Forecasting",
                "End-to-end ownership: Data Cleaning to Live Deployment",
                "Real-world retail analytics across 149,116 transactions",
            ],
            None,
            "Hello everyone! In this video, I want to share my internship experience and learnings from working on the Afficionado Coffee Roasters Demand Forecasting project with Unified Mentor.",
        ),
        (
            "Key Technical Learnings",
            [
                "Time-series reconstruction & handling missing intervals",
                "Feature engineering with lags, rolling windows & seasonality",
                "Comparing Statistical (SARIMA, Holt-Winters) vs. ML (Gradient Boosting)",
                "Building interactive decision tools with Streamlit & Plotly",
            ],
            charts["kpis"],
            "During this project, I gained hands-on experience building continuous time series from raw point-of-sale logs, preventing data leakage with chronological splits, and benchmarking statistical models like SARIMA and Exponential Smoothing against Gradient Boosting.",
        ),
        (
            "Challenges & Feedback",
            [
                "Solved chronological date reconstruction from time rollovers",
                "Balanced forecast accuracy with uncertainty intervals for waste reduction",
                "Unified Mentor's structured milestones kept the project practical",
                "Thank you to the Unified Mentor team for the guidance!",
            ],
            charts["forecast"],
            "One key challenge was quantifying uncertainty so managers can balance perishable waste against stockouts. Implementing 95 percent confidence intervals and deploying everything in a fast Streamlit dashboard was a rewarding milestone. Thank you to Unified Mentor for a great learning experience!",
        ),
    ]

    print("Generating project_explanation.mp4...")
    await build_video(project_slides, VIDEO_DIR / "project_explanation.mp4", "proj")
    print("Generating internship_experience_feedback.mp4...")
    await build_video(internship_slides, VIDEO_DIR / "internship_experience_feedback.mp4", "intern")
    print("Done! Videos saved in", VIDEO_DIR)


if __name__ == "__main__":
    asyncio.run(main())
