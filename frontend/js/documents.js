/**
 * Corporate Filing Intelligence - Multi-Document Attachment & Status Controller
 * Manages immediate PDF/DOCX uploads (single or multiple), background polling until
 * full 'ready' completion, multi-document selection toggle, and 2-way deletion.
 */

import {
  deleteDocumentApi,
  escapeHtml,
  fetchDocumentsApi,
  fetchDocumentStatusApi,
  uploadDocumentApi,
} from "./api.js";

const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".pdf", ".docx"];
const POLL_INTERVAL_MS = 2000;
const SELECTED_DOCS_STORAGE_KEY = "cfi_selected_doc_ids";

const STATUS_META = {
  uploading: { label: "Đang tải lên...", cssClass: "status-processing" },
  processing: { label: "Đang xử lý...", cssClass: "status-processing" },
  lexical_ready: { label: "Đang xử lý...", cssClass: "status-processing" },
  ready: { label: "Hoàn tất", cssClass: "status-ready" },
  failed: { label: "Lỗi xử lý", cssClass: "status-failed" },
};

function hasAllowedExtension(filename) {
  const lower = String(filename || "").toLowerCase();
  return ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function createDocumentController({ attachBtn, fileInput, barEl, listEl, noticeEl }) {
  /** @type {Map<string, object>} */
  const docsById = new Map();
  /** @type {Map<string, number>} */
  const pollTimers = new Map();
  /** @type {Set<string>} */
  const selectedDocIds = new Set();
  /** @type {string[]} */
  const uploadingNames = [];
  let noticeTimer = null;

  function persistSelection() {
    try {
      const ids = Array.from(selectedDocIds);
      if (ids.length > 0) {
        sessionStorage.setItem(SELECTED_DOCS_STORAGE_KEY, JSON.stringify(ids));
      } else {
        sessionStorage.removeItem(SELECTED_DOCS_STORAGE_KEY);
      }
    } catch (_err) {
      // Ignore storage quota or privacy-mode errors
    }
  }

  function showNotice(message, isError = true) {
    if (!noticeEl) return;
    if (noticeTimer) {
      clearTimeout(noticeTimer);
      noticeTimer = null;
    }
    if (!message) {
      noticeEl.style.display = "none";
      noticeEl.textContent = "";
      updateBarVisibility();
      return;
    }
    noticeEl.textContent = message;
    noticeEl.className = `doc-attachment-notice ${isError ? "is-error" : "is-info"}`;
    noticeEl.style.display = "flex";
    updateBarVisibility();
    noticeTimer = window.setTimeout(() => {
      noticeEl.style.display = "none";
      noticeEl.textContent = "";
      updateBarVisibility();
    }, 6000);
  }

  function updateBarVisibility() {
    if (!barEl) return;
    const hasNotice = noticeEl && noticeEl.style.display !== "none" && noticeEl.textContent.trim().length > 0;
    const hasChips = docsById.size > 0 || uploadingNames.length > 0;
    barEl.style.display = hasChips || hasNotice ? "flex" : "none";
    if (attachBtn) {
      attachBtn.classList.toggle("has-active-doc", selectedDocIds.size > 0);
    }
  }

  function stopPolling(docId) {
    const timer = pollTimers.get(docId);
    if (timer) {
      clearInterval(timer);
      pollTimers.delete(docId);
    }
  }

  function startPolling(docId) {
    if (pollTimers.has(docId)) return;
    const timer = window.setInterval(async () => {
      const updated = await fetchDocumentStatusApi(docId);
      if (!updated) {
        stopPolling(docId);
        docsById.delete(docId);
        selectedDocIds.delete(docId);
        persistSelection();
        render();
        return;
      }
      docsById.set(docId, updated);
      if (updated.status === "ready" || updated.status === "failed") {
        stopPolling(docId);
        if (updated.status === "failed" && updated.error_message) {
          showNotice(`Lỗi xử lý "${updated.filename}": ${updated.error_message}`, true);
        }
      }
      render();
    }, POLL_INTERVAL_MS);
    pollTimers.set(docId, timer);
  }

  function render() {
    if (!listEl) return;
    const items = Array.from(docsById.values()).sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    const chips = [];

    uploadingNames.forEach((name) => {
      chips.push(`
        <div class="doc-chip is-uploading">
          <span class="doc-chip-name">${escapeHtml(name)}</span>
          <span class="doc-status-badge status-processing">
            <span class="doc-status-dot"></span>Đang tải lên...
          </span>
        </div>
      `);
    });

    items.forEach((doc) => {
      const isSelected = selectedDocIds.has(doc.doc_id);
      const meta = STATUS_META[doc.status] || STATUS_META.processing;
      const pagesSuffix = doc.page_count ? ` · ${doc.page_count} tr` : "";
      const tipText =
        doc.status === "failed" && doc.error_message
          ? doc.error_message
          : isSelected
            ? "Đang chọn — bấm để bỏ chọn"
            : "Bấm để chọn tài liệu này (có thể chọn nhiều file)";

      const selectBadge = isSelected
        ? '<span class="doc-chip-check is-checked" aria-hidden="true">✓</span>'
        : '<span class="doc-chip-check" aria-hidden="true"></span>';

      chips.push(`
        <div class="doc-chip ${isSelected ? "is-selected" : "is-unselected"}" data-doc-id="${escapeHtml(doc.doc_id)}" title="${escapeHtml(tipText)}">
          <button type="button" class="doc-chip-select" data-action="toggle" data-doc-id="${escapeHtml(doc.doc_id)}" aria-pressed="${isSelected ? "true" : "false"}">
            ${selectBadge}
            <span class="doc-chip-name">${escapeHtml(doc.filename)}</span>
            <span class="doc-status-badge ${meta.cssClass}">
              <span class="doc-status-dot"></span>${escapeHtml(meta.label)}${escapeHtml(pagesSuffix)}
            </span>
          </button>
          <button type="button" class="doc-chip-delete" data-action="delete" data-doc-id="${escapeHtml(doc.doc_id)}" title="Xóa tài liệu khỏi hệ thống" aria-label="Xóa tài liệu">
            ×
          </button>
        </div>
      `);
    });

    listEl.innerHTML = chips.join("");
    updateBarVisibility();
  }

  async function handleFileSelect(file) {
    if (!file) return;
    if (!hasAllowedExtension(file.name)) {
      showNotice("Chỉ hỗ trợ định dạng tệp .pdf và .docx.", true);
      return;
    }
    if (file.size <= 0) {
      showNotice("Tệp đính kèm bị rỗng.", true);
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      showNotice("Tệp vượt quá giới hạn tối đa 50 MB.", true);
      return;
    }

    showNotice("", false);
    uploadingNames.push(file.name);
    render();

    try {
      const manifest = await uploadDocumentApi(file);
      const idx = uploadingNames.indexOf(file.name);
      if (idx !== -1) uploadingNames.splice(idx, 1);
      if (manifest && manifest.doc_id) {
        docsById.set(manifest.doc_id, manifest);
        selectedDocIds.add(manifest.doc_id);
        persistSelection();
        if (manifest.status === "processing" || manifest.status === "lexical_ready") {
          startPolling(manifest.doc_id);
        }
      }
    } catch (err) {
      const idx = uploadingNames.indexOf(file.name);
      if (idx !== -1) uploadingNames.splice(idx, 1);
      showNotice(err.message || "Không thể tải tài liệu lên.", true);
    } finally {
      render();
    }
  }

  async function handleDelete(docId) {
    stopPolling(docId);
    const ok = await deleteDocumentApi(docId);
    docsById.delete(docId);
    selectedDocIds.delete(docId);
    persistSelection();
    if (!ok) {
      showNotice("Không thể xóa tài liệu trên máy chủ hoặc tài liệu đã hết hạn.", true);
    }
    render();
  }

  async function hydrate() {
    try {
      const data = await fetchDocumentsApi();
      const docs = (data && data.documents) || [];
      docs.forEach((doc) => {
        docsById.set(doc.doc_id, doc);
        if (doc.status === "processing" || doc.status === "lexical_ready") {
          startPolling(doc.doc_id);
        }
      });

      let savedIds = [];
      try {
        const raw = sessionStorage.getItem(SELECTED_DOCS_STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) savedIds = parsed;
        }
      } catch (_err) {
        savedIds = [];
      }

      savedIds.forEach((id) => {
        if (docsById.has(id)) selectedDocIds.add(id);
      });
      if (selectedDocIds.size === 0 && docs.length === 1 && docs[0].status !== "failed") {
        selectedDocIds.add(docs[0].doc_id);
      }
      persistSelection();
      render();
    } catch (_err) {
      // Ignore transient hydration failures on startup
    }
  }

  function bindEvents() {
    if (attachBtn && fileInput) {
      attachBtn.addEventListener("click", () => {
        fileInput.click();
      });
      fileInput.addEventListener("change", async () => {
        const chosenList = fileInput.files ? Array.from(fileInput.files) : [];
        fileInput.value = "";
        for (const chosen of chosenList) {
          await handleFileSelect(chosen);
        }
      });
    }

    if (listEl) {
      listEl.addEventListener("click", async (e) => {
        const deleteBtn = e.target.closest("[data-action='delete']");
        if (deleteBtn) {
          e.stopPropagation();
          const id = deleteBtn.getAttribute("data-doc-id");
          if (id) await handleDelete(id);
          return;
        }
        const toggleBtn = e.target.closest("[data-action='toggle']");
        if (toggleBtn) {
          const id = toggleBtn.getAttribute("data-doc-id");
          if (!id) return;
          if (selectedDocIds.has(id)) {
            selectedDocIds.delete(id);
          } else {
            selectedDocIds.add(id);
          }
          persistSelection();
          showNotice("", false);
          render();
        }
      });
    }
  }

  bindEvents();

  return {
    hydrate,
    getActiveDocuments() {
      return Array.from(selectedDocIds)
        .map((id) => docsById.get(id))
        .filter(Boolean);
    },
    getActiveDocument() {
      const list = Array.from(selectedDocIds)
        .map((id) => docsById.get(id))
        .filter(Boolean);
      return list[0] || null;
    },
    clearSelection() {
      selectedDocIds.clear();
      persistSelection();
      render();
    },
    showNotice,
    destroy() {
      pollTimers.forEach((timer) => clearInterval(timer));
      pollTimers.clear();
    },
  };
}
