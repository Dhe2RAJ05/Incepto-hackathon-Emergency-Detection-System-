/* ── Vigilo Frontend Logic ─────────────────────────── */

(() => {
    // DOM refs
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('fileInfo');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const removeBtn = document.getElementById('removeBtn');
    const uploadBtn = document.getElementById('uploadBtn');
    const progressSection = document.getElementById('progressSection');
    const progressLabel = document.getElementById('progressLabel');
    const progressPct = document.getElementById('progressPct');
    const progressFill = document.getElementById('progressFill');
    const statusMsg = document.getElementById('statusMsg');
    const downloadBtn = document.getElementById('downloadBtn');
    const resetBtn = document.getElementById('resetBtn');

    let selectedFile = null;

    // ── Helpers ──
    function formatBytes(bytes) {
        if (bytes === 0) return '0 B';
        const k = 1024;
        const sizes = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
    }

    function showEl(el) { el.classList.add('show'); }
    function hideEl(el) { el.classList.remove('show'); }

    function setStatus(text, type) {
        statusMsg.className = 'status-msg show ' + type;
        statusMsg.innerHTML = text;
    }

    function clearStatus() {
        statusMsg.className = 'status-msg';
        statusMsg.innerHTML = '';
    }

    function setProgress(pct, label) {
        progressFill.style.width = pct + '%';
        progressPct.textContent = Math.round(pct) + '%';
        if (label) progressLabel.innerHTML = label;
    }

    // ── File Selection ──
    function selectFile(file) {
        if (!file) return;
        selectedFile = file;
        fileName.textContent = file.name;
        fileSize.textContent = formatBytes(file.size);
        showEl(fileInfo);
        showEl(uploadBtn);
        clearStatus();
        hideEl(downloadBtn);
        hideEl(resetBtn);
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = '';
        hideEl(fileInfo);
        hideEl(uploadBtn);
        hideEl(progressSection);
        hideEl(downloadBtn);
        hideEl(resetBtn);
        clearStatus();
        setProgress(0);
    }

    // Click to browse
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) selectFile(fileInput.files[0]);
    });

    // Drag & Drop
    ['dragenter', 'dragover'].forEach(evt => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });
    });
    ['dragleave', 'drop'].forEach(evt => {
        dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'));
    });
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('video/')) {
            selectFile(file);
        } else {
            setStatus('⚠️ Please drop a video file.', 'error');
        }
    });

    // Remove
    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFile();
    });

    // ── Upload ──
    uploadBtn.addEventListener('click', () => {
        if (!selectedFile) return;

        uploadBtn.disabled = true;
        hideEl(uploadBtn);
        showEl(progressSection);
        setProgress(0, '<span class="spinner"></span> Uploading…');

        const formData = new FormData();
        formData.append('video', selectedFile);

        const xhr = new XMLHttpRequest();

        // Upload progress
        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const pct = (e.loaded / e.total) * 100;
                setProgress(pct, '<span class="spinner"></span> Uploading…');
            }
        });

        xhr.addEventListener('load', () => {
            if (xhr.status === 202) {
                const { job_id } = JSON.parse(xhr.responseText);
                setProgress(100, '✅ Upload complete');
                setTimeout(() => pollStatus(job_id), 500);
            } else {
                const err = JSON.parse(xhr.responseText);
                setStatus('❌ ' + (err.error || 'Upload failed'), 'error');
                showEl(uploadBtn);
                uploadBtn.disabled = false;
                hideEl(progressSection);
            }
        });

        xhr.addEventListener('error', () => {
            setStatus('❌ Network error. Is the server running?', 'error');
            showEl(uploadBtn);
            uploadBtn.disabled = false;
            hideEl(progressSection);
        });

        xhr.open('POST', '/upload');
        xhr.send(formData);
    });

    // ── SSE Progress Polling ──
    function pollStatus(jobId) {
        setProgress(0, '<span class="spinner"></span> Loading AI models…');

        const evtSource = new EventSource('/status/' + jobId);

        evtSource.addEventListener('message', (e) => {
            const data = JSON.parse(e.data);

            if (data.status === 'not_found') {
                evtSource.close();
                setStatus('❌ Job not found.', 'error');
                showResetState();
                return;
            }

            if (data.status === 'loading_models') {
                setProgress(0, '<span class="spinner"></span> Loading AI models… (first run may take a minute)');
            }

            if (data.status === 'processing') {
                const pct = data.total > 0 ? (data.progress / data.total) * 100 : 0;
                const framesText = data.total > 0 ? ` — ${data.progress}/${data.total} frames` : '';
                setProgress(pct, '<span class="spinner"></span> Analyzing video' + framesText);
            }

            if (data.status === 'done') {
                evtSource.close();
                setProgress(100, '✅ Analysis complete!');
                setStatus('🎉 Your video has been analyzed successfully!', 'success');
                downloadBtn.href = '/download/' + data.output_file;
                showEl(downloadBtn);
                showEl(resetBtn);
            }

            if (data.status === 'error') {
                evtSource.close();
                setStatus('❌ Processing error: ' + data.error, 'error');
                showResetState();
            }
        });

        evtSource.addEventListener('error', () => {
            evtSource.close();
            setStatus('❌ Connection to server lost.', 'error');
            showResetState();
        });
    }

    function showResetState() {
        hideEl(progressSection);
        showEl(resetBtn);
        uploadBtn.disabled = false;
    }

    // ── Reset ──
    resetBtn.addEventListener('click', () => {
        clearFile();
        dropZone.style.display = '';
    });

})();
