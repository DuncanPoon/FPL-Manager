const palette = ["#e0b44b", "#7dcea0", "#8fb8d6", "#e07a6a", "#d7a6e8", "#f0d7a3", "#9ad0c2", "#f2b880"];

function buildChart(mode) {
  const labels = window.TREND_DATA.gameweeks.map((gw) => `GW${gw}`);
  const datasets = window.TREND_DATA.players.map((player, index) => ({
    label: player.name,
    data: mode === "weekly" ? player.weekly : player.cumulative,
    borderColor: palette[index % palette.length],
    backgroundColor: palette[index % palette.length],
    tension: 0.25,
    fill: false,
  }));

  const canvas = document.getElementById("trend-chart");
  if (window.trendChart) {
    window.trendChart.destroy();
  }
  window.trendChart = new Chart(canvas, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      animation: false,
      plugins: {
        legend: { labels: { color: "#f4efe2" } },
      },
      scales: {
        x: { ticks: { color: "#c9bea4" }, grid: { color: "rgba(232,220,186,0.08)" } },
        y: { ticks: { color: "#c9bea4" }, grid: { color: "rgba(232,220,186,0.08)" } },
      },
    },
  });
}

document.querySelectorAll(".chart-toggle").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".chart-toggle").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    buildChart(button.dataset.mode);
  });
});

buildChart("cumulative");
