// ===== Upload and Analysis Handler =====

document.addEventListener('DOMContentLoaded', function() {
    // Get DOM elements
    const uploadArea = document.getElementById('uploadArea');
    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    const previewContainer = document.getElementById('previewContainer');
    const imageInput = document.getElementById('imageInput');
    const imagePreview = document.getElementById('imagePreview');
    const removeBtn = document.getElementById('removeBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const errorMessage = document.getElementById('errorMessage');
    const btnText = document.querySelector('.btn-text');
    const btnLoader = document.querySelector('.btn-loader');

    // Click on upload area to select file
    if (uploadPlaceholder) {
        uploadPlaceholder.addEventListener('click', () => {
            imageInput.click();
        });
    }

    // Drag and drop functionality
    if (uploadArea) {
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });
    }

    // File input change
    if (imageInput) {
        imageInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });
    }

    // Handle file upload
    function handleFile(file) {
        // Validate file type
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
        if (!validTypes.includes(file.type)) {
            showError('Please upload a valid image file (PNG, JPG, or JPEG)');
            return;
        }

        // Validate file size (max 10MB)
        const maxSize = 10 * 1024 * 1024; // 10MB in bytes
        if (file.size > maxSize) {
            showError('File size must be less than 10MB');
            return;
        }

        // Clear any previous errors
        hideError();

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            uploadPlaceholder.style.display = 'none';
            previewContainer.style.display = 'block';
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // Remove image
    if (removeBtn) {
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            imageInput.value = '';
            imagePreview.src = '';
            uploadPlaceholder.style.display = 'block';
            previewContainer.style.display = 'none';
            analyzeBtn.disabled = true;
            hideError();
        });
    }

    // Analyze image
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', async () => {
            if (!imageInput.files.length) {
                showError('Please select an image first');
                return;
            }

            const file = imageInput.files[0];
            
            // Show loading state
            btnText.style.display = 'none';
            btnLoader.style.display = 'flex';
            analyzeBtn.disabled = true;
            hideError();

            try {
                // Create form data
                const formData = new FormData();
                formData.append('file', file);

                // Send to backend
                const response = await fetch('/analyze', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    throw new Error('Analysis failed. Please try again.');
                }

                const data = await response.json();

                // Check for errors in response
                if (data.error) {
                    throw new Error(data.error);
                }

                // Store result in sessionStorage
                sessionStorage.setItem('analysisResult', JSON.stringify(data));

                // Redirect to results page
                window.location.href = '/results.html';

            } catch (error) {
                console.error('Analysis error:', error);
                showError(error.message || 'An error occurred during analysis. Please try again.');
                
                // Reset button state
                btnText.style.display = 'block';
                btnLoader.style.display = 'none';
                analyzeBtn.disabled = false;
            }
        });
    }

    // Show error message
    function showError(message) {
        if (errorMessage) {
            errorMessage.textContent = message;
            errorMessage.style.display = 'block';
        }
    }

    // Hide error message
    function hideError() {
        if (errorMessage) {
            errorMessage.style.display = 'none';
        }
    }
});

// ===== Helper Functions =====

// Format file size
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Validate image dimensions (optional)
function validateImageDimensions(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => {
                // You can add dimension validation here if needed
                // For now, we'll just resolve
                resolve(true);
            };
            img.onerror = () => {
                reject(new Error('Invalid image file'));
            };
            img.src = e.target.result;
        };
        reader.onerror = () => {
            reject(new Error('Error reading file'));
        };
        reader.readAsDataURL(file);
    });
}

// ===== Service Worker for Offline Support (Optional) =====

// Check if service workers are supported
if ('serviceWorker' in navigator) {
    // You can register a service worker here for offline functionality
    // navigator.serviceWorker.register('/sw.js');
}

// ===== Analytics (Optional) =====

// Track page views
function trackPageView(page) {
    // Add your analytics code here
    console.log('Page view:', page);
}

// Track events
function trackEvent(category, action, label) {
    // Add your analytics code here
    console.log('Event:', category, action, label);
}

// Call on page load
trackPageView(window.location.pathname);