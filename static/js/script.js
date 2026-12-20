// Shared frontend utilities for AI Powered Smart Inventory & Sales Prediction System

document.addEventListener("DOMContentLoaded", () => {
    const toggleBtn = document.getElementById("sidebarToggle");
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", () => {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("show");
        });
        backdrop.addEventListener("click", () => {
            sidebar.classList.remove("open");
            backdrop.classList.remove("show");
        });
    }

    // Auto-dismiss non-danger flash alerts after 5s
    document.querySelectorAll(".alert-auto-dismiss").forEach((el) => {
        setTimeout(() => {
            if (window.bootstrap && bootstrap.Alert) {
                const bsAlert = bootstrap.Alert.getOrCreateInstance(el);
                bsAlert.close();
            }
        }, 5000);
    });
});

// Chart.js default typography & color palette
if (window.Chart) {
    Chart.defaults.font.family = '"Inter", "Segoe UI", system-ui, sans-serif';
    Chart.defaults.color = "#475569";
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.padding = 14;
}

const formatCurrency = (val) => {
    return new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        maximumFractionDigits: val >= 1000 ? 0 : 2,
    }).format(val || 0);
};

const formatNumber = (val) => {
    return new Intl.NumberFormat("en-US").format(Math.round(val || 0));
};
