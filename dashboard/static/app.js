/**
 * Offline UI helpers for the Face Attendance Dashboard.
 * Zero external dependencies.
 */
(function () {
  "use strict";

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function showToast(message, type) {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const el = document.createElement("div");
    el.className = "toast" + (type ? " flash-" + type : "");
    el.textContent = message;
    container.appendChild(el);

    setTimeout(() => {
      el.remove();
    }, 3500);
  }

  async function postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Requested-With": "XMLHttpRequest",
        "X-CSRFToken": getCsrfToken(),
      },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || "Request failed (" + res.status + ")");
    }
    return data;
  }

  window.AppUI = {
    getCsrfToken,
    showToast,
    postJson,
  };
})();
