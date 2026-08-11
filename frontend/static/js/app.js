/* app.js — QuIM-RAG Frontend */

// ── Toast Notifications ───────────────────────────────────────

function showToast(message, type = 'info') {
    let container = document.getElementById('toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toast-container';
        container.className = 'toast-container';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(20px)';
        toast.style.transition = 'all 0.2s';
        setTimeout(() => toast.remove(), 200);
    }, 4000);
}


// ── File Upload ───────────────────────────────────────────────

function initUpload() {
    const area = document.getElementById('upload-area');
    const input = document.getElementById('file-input');
    if (!area || !input) return;

    area.addEventListener('click', () => input.click());

    area.addEventListener('dragover', (e) => {
        e.preventDefault();
        area.classList.add('dragover');
    });

    area.addEventListener('dragleave', () => {
        area.classList.remove('dragover');
    });

    area.addEventListener('drop', (e) => {
        e.preventDefault();
        area.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            uploadFiles(e.dataTransfer.files);
        }
    });

    input.addEventListener('change', () => {
        if (input.files.length > 0) {
            uploadFiles(input.files);
            input.value = '';
        }
    });
}

async function uploadFiles(files) {
    for (const file of files) {
        await uploadSingleFile(file);
    }
    // Refresh document list after all uploads
    loadDocuments();
}

async function uploadSingleFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    showToast(`Uploading "${file.name}"...`, 'info');

    try {
        const resp = await fetch('/api/documents/upload/', {
            method: 'POST',
            body: formData,
            headers: {
                'X-CSRFToken': getCSRFToken(),
            },
        });

        const data = await resp.json();

        if (resp.ok) {
            if (data.status === 'processed') {
                showToast(`"${data.title}" processed — ${data.chunk_count} chunks`, 'success');
            } else if (data.status === 'failed') {
                showToast(`"${data.title}" processing failed: ${data.error_message}`, 'error');
            } else {
                showToast(`"${data.title}" uploaded`, 'success');
            }
        } else {
            showToast(data.error || 'Upload failed', 'error');
        }
    } catch (err) {
        showToast(`Upload error: ${err.message}`, 'error');
    }
}


// ── Document List ─────────────────────────────────────────────

async function loadDocuments() {
    const tbody = document.getElementById('doc-table-body');
    const empty = document.getElementById('doc-empty');
    if (!tbody) return;

    try {
        const resp = await fetch('/api/documents/');
        const data = await resp.json();
        const docs = data.documents || [];

        if (docs.length === 0) {
            tbody.innerHTML = '';
            if (empty) empty.style.display = 'block';
            return;
        }

        if (empty) empty.style.display = 'none';

        tbody.innerHTML = docs.map(doc => `
            <tr>
                <td style="color: var(--text-primary); font-weight: 500;">${escHtml(doc.title)}</td>
                <td>${escHtml(doc.source_type)}</td>
                <td><span class="badge badge-${doc.status}">${doc.status}</span></td>
                <td class="text-mono">${formatBytes(doc.file_size)}</td>
                <td>${doc.page_count ?? '—'}</td>
                <td>${doc.chunk_count}</td>
                <td>${formatDate(doc.uploaded_at)}</td>
                <td>
                    <div class="flex gap-2">
                        <button class="btn btn-ghost btn-sm" onclick="viewChunks(${doc.id})" title="View Chunks">🔍</button>
                        <button class="btn btn-ghost btn-sm" onclick="reprocessDoc(${doc.id})" title="Reprocess">🔄</button>
                        <button class="btn btn-danger btn-sm" onclick="deleteDoc(${doc.id}, '${escHtml(doc.title)}')" title="Delete">✕</button>
                    </div>
                </td>
            </tr>
        `).join('');
    } catch (err) {
        showToast(`Failed to load documents: ${err.message}`, 'error');
    }
}


// ── View Chunks (Modal) ───────────────────────────────────────

async function viewChunks(docId) {
    const overlay = document.getElementById('modal-overlay');
    const title = document.getElementById('modal-title');
    const body = document.getElementById('modal-body');
    if (!overlay || !body) return;

    title.textContent = 'Loading...';
    body.innerHTML = '<div style="text-align:center;padding:24px;"><div class="processing-spinner"></div></div>';
    overlay.classList.add('open');

    try {
        const resp = await fetch(`/api/documents/${docId}/`);
        const doc = await resp.json();

        title.textContent = `${doc.title} — ${doc.chunks.length} chunks`;

        if (doc.chunks.length === 0) {
            body.innerHTML = '<div class="empty-state"><p>No chunks yet</p></div>';
            return;
        }

        body.innerHTML = doc.chunks.map(chunk => `
            <div class="chunk-item">
                <div class="chunk-header">
                    <span class="chunk-index">Chunk #${chunk.chunk_index}</span>
                    <div class="chunk-meta">
                        <span>${chunk.token_count} tokens</span>
                        <span>${chunk.char_count} chars</span>
                        ${chunk.start_page ? `<span>pp. ${chunk.start_page}–${chunk.end_page || chunk.start_page}</span>` : ''}
                    </div>
                </div>
                ${chunk.section_heading ? `<div style="font-size:12px;color:var(--accent);margin-bottom:6px;font-weight:600;">${escHtml(chunk.section_heading)}</div>` : ''}
                <div class="chunk-content">${escHtml(chunk.content)}</div>
                ${chunk.metadata.key_terms && chunk.metadata.key_terms.length > 0 ? `
                    <div style="margin-top:8px;display:flex;gap:4px;flex-wrap:wrap;">
                        ${chunk.metadata.key_terms.slice(0, 6).map(t => `<span class="badge badge-processing">${escHtml(t)}</span>`).join('')}
                    </div>
                ` : ''}
            </div>
        `).join('');
    } catch (err) {
        body.innerHTML = `<div class="empty-state"><p>Error loading document: ${err.message}</p></div>`;
    }
}

function closeModal() {
    const overlay = document.getElementById('modal-overlay');
    if (overlay) overlay.classList.remove('open');
}


// ── Delete & Reprocess ────────────────────────────────────────

async function deleteDoc(docId, title) {
    if (!confirm(`Delete "${title}"? This cannot be undone.`)) return;

    try {
        const resp = await fetch(`/api/documents/${docId}/delete/`, {
            method: 'DELETE',
            headers: { 'X-CSRFToken': getCSRFToken() },
        });
        if (resp.ok) {
            showToast(`"${title}" deleted`, 'success');
            loadDocuments();
        } else {
            showToast('Delete failed', 'error');
        }
    } catch (err) {
        showToast(`Delete error: ${err.message}`, 'error');
    }
}

async function reprocessDoc(docId) {
    showToast('Reprocessing...', 'info');
    try {
        const resp = await fetch(`/api/documents/${docId}/reprocess/`, {
            method: 'POST',
            headers: { 'X-CSRFToken': getCSRFToken() },
        });
        const data = await resp.json();
        if (resp.ok) {
            showToast(`"${data.title}" reprocessed — ${data.chunk_count} chunks`, 'success');
            loadDocuments();
        } else {
            showToast('Reprocess failed', 'error');
        }
    } catch (err) {
        showToast(`Reprocess error: ${err.message}`, 'error');
    }
}


// ── Helpers ───────────────────────────────────────────────────

function getCSRFToken() {
    const cookie = document.cookie.split(';').find(c => c.trim().startsWith('csrftoken='));
    return cookie ? cookie.split('=')[1] : '';
}

function escHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function formatBytes(bytes) {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function formatDate(isoStr) {
    if (!isoStr) return '—';
    const d = new Date(isoStr);
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function formatNumber(n) {
    if (n === null || n === undefined) return '0';
    return n.toLocaleString();
}


// ── Init ──────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    initUpload();

    // Auto-load documents list if on documents page
    if (document.getElementById('doc-table-body')) {
        loadDocuments();
    }

    // Close modal on overlay click
    const overlay = document.getElementById('modal-overlay');
    if (overlay) {
        overlay.addEventListener('click', (e) => {
            if (e.target === overlay) closeModal();
        });
    }
});
