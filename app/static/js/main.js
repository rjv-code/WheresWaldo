document.addEventListener("DOMContentLoaded", () => {
    const root = document.documentElement;
    const themeButton = document.getElementById("theme-toggle");
    const chatForm = document.getElementById("chat-form");
    const sendButton = document.querySelector(".send-btn");
    const messageInput = document.getElementById("message-input");
    const messages = document.getElementById("chat-messages");
    const searchMethod = document.getElementById("searchMethod");
    const newChatButton = document.getElementById("new-chat");
    const welcome = document.getElementById("welcome");
    const attachButton = document.getElementById("attach-btn");
    const imagePreview = document.getElementById("image-preview");
    const previewImage = document.getElementById("preview-image");
    const previewFilename = document.getElementById("preview-filename");
    const removeImageButton = document.getElementById("remove-image");
    const uploadError = document.getElementById("upload-error");
    const imageInput = document.getElementById("image-input");

    let selectedImage = null;
    let previewUrl = null;
    let isSubmitting = false;

    const allowedTypes = [
        "image/png",
        "image/jpeg",
        "image/webp"
    ];

    const maxImageSize = 10485760; // 10 MB

    // default to dark or load theme
    let savedTheme = "dark";

    try {
        savedTheme = localStorage.getItem("waldo-theme") || "dark";
    } catch (error) {
        console.warn("Couldn't load theme...");
    }

    function setTheme(theme) {
        root.dataset.theme = theme;

        themeButton.textContent = theme === "dark"
            ? "Switch to light mode"
            : "Switch to dark mode";

        try {
            localStorage.setItem("waldo-theme", theme);
        } catch (error) {
            console.warn("Couldn't save theme...");
        }
    }

    setTheme(savedTheme === "light" ? "light" : "dark");

    themeButton.addEventListener("click", () => {
        setTheme(root.dataset.theme === "dark" ? "light" : "dark");
    });

    function showUploadError(message) {
        uploadError.textContent = message;
        uploadError.hidden = false;
    }

    function clearUploadError() {
        uploadError.textContent = "";
        uploadError.hidden = true;
    }

    function setSubmitting(submitting){
        isSubmitting = submitting;

        // disable sending and image changes while processing
        sendButton.disabled = submitting;
        attachButton.disabled = submitting;
        removeImageButton.disabled = submitting;
        imageInput.disabled = submitting;
        newChatButton.disabled = submitting;
        messageInput.readOnly = submitting;
        searchMethod.disabled = submitting;

        // update button appearance
        sendButton.textContent = submitting ? "..." : "↑";
        sendButton.setAttribute("aria-label", submitting ? "Processing image" : "Send message");
    }

    function clearSelectedImage() {
        selectedImage = null;
        imageInput.value = "";

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }

        previewImage.removeAttribute("src");
        previewFilename.textContent = "";
        imagePreview.hidden = true;
        clearUploadError();
    }

    attachButton.addEventListener("click", () => {
        imageInput.click();
    });


    // Handle image selection and display its preview
    imageInput.addEventListener("change", () => {
        const file = imageInput.files[0];

        // User cancelled the file picker
        if (!file) return;

        // Clear any previous attachment
        clearSelectedImage();

        // Validate image format
        if (!allowedTypes.includes(file.type)) {
            showUploadError(
                "Please select a PNG, JPEG or WebP image."
            );
            return;
        }

        // Validate image size
        if (file.size > maxImageSize) {
            showUploadError(
                "The image must be 10 MB or smaller."
            );
            return;
        }

        // Store the selected file
        selectedImage = file;

        // Create a temporary URL for the browser preview
        previewUrl = URL.createObjectURL(file);

        // Display the image and its filename
        previewImage.src = previewUrl;
        previewFilename.textContent = file.name;
        imagePreview.hidden = false;
    });

    // Allow users to remove their selected image
    removeImageButton.addEventListener("click", () => {
        clearSelectedImage();
    });


    // Add a message to the conversation
    function addMessage(text, sender) {
        const message = document.createElement("div");
        message.classList.add("message", sender);

        // prevent text being parsed as HTML
        message.textContent = text;

        messages.appendChild(message);
        messages.scrollTop = messages.scrollHeight;
    }


    // Show the user's original uploaded image
    function addImageMessage(file) {
        const message = document.createElement("div");
        message.classList.add("message", "user");

        const image = document.createElement("img");
        const imageUrl = URL.createObjectURL(file);

        image.src = imageUrl;
        image.alt = file.name;
        image.classList.add("chat-image");

        image.addEventListener("load", () => {
            URL.revokeObjectURL(imageUrl);
        }, {once: true});

        message.appendChild(image);
        messages.appendChild(message);
        messages.scrollTop = messages.scrollHeight;
    }



    // show annotated image as separate response
    function addAnnotatedImageMessage(file, detections) {
        if (!detections || detections.length === 0) return;

        const message = document.createElement("div");
        message.classList.add("message", "assistant");

        const image = new Image();
        const imageUrl = URL.createObjectURL(file);

        image.onload = () => {
            URL.revokeObjectURL(imageUrl);

            const canvas = document.createElement("canvas");
            canvas.width = image.naturalWidth;
            canvas.height = image.naturalHeight;

            const ctx = canvas.getContext("2d");
            if (!ctx) return;

            ctx.drawImage(image, 0, 0);

            // draw a box around the highest-confidence candidate
            const detection = detections[0];

            // Keep bounding-box coordinates within the image
            const x1 = Math.max(0, Math.min(detection.x1, canvas.width));
            const y1 = Math.max(0, Math.min(detection.y1, canvas.height));
            const x2 = Math.max(0, Math.min(detection.x2, canvas.width));
            const y2 = Math.max(0, Math.min(detection.y2, canvas.height));

            if (x2 <= x1 || y2 <= y1) return;

            const lineWidth = Math.max(5, Math.round(Math.min(canvas.width, canvas.height) / 200));

            // High-contrast bounding box around the actual detection
            ctx.strokeStyle = "#111827";
            ctx.lineWidth = lineWidth + 12;
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

            ctx.strokeStyle = "#FF00FF";
            ctx.lineWidth = lineWidth + 4;
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

            // Visible center marker for small detections
            const centerX = (x1 + x2) / 2;
            const centerY = (y1 + y2) / 2;
            const radius = Math.max(40, Math.min(canvas.width, canvas.height) / 35);

            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
            ctx.strokeStyle = "#111827";
            ctx.lineWidth = lineWidth + 12;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
            ctx.strokeStyle = "#00FFFF";
            ctx.lineWidth = lineWidth + 4;
            ctx.stroke();

            // Create an annotated image without modifying the original
            canvas.toBlob((blob) => {
                if (!blob) return;

                const annotatedUrl = URL.createObjectURL(blob);
                const annotatedImage = document.createElement("img");

                annotatedImage.src = annotatedUrl;
                annotatedImage.alt = "Image with possible Waldo location marked";
                annotatedImage.classList.add("chat-image");

                annotatedImage.addEventListener("load", () => {
                    URL.revokeObjectURL(annotatedUrl);
                }, { once: true });

                message.appendChild(annotatedImage);

                // Add correction button
                addCorrectionButton(annotatedImage, detection, `image-${Date.now()}`, canvas.width, canvas.height);
                messages.scrollTop = messages.scrollHeight;

            }, "image/png");
        };

        image.onerror = () => {
            URL.revokeObjectURL(imageUrl);
            message.textContent = "Couldn't generate the annotated image.";
        };

        image.src = imageUrl;

        messages.appendChild(message);
        messages.scrollTop = messages.scrollHeight;
    }


    // handle chat form
    chatForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        // prevent duplicate submissions
        if (isSubmitting) return;

        const text = messageInput.value.trim();

        // need to have either text or an image
        if (!text && !selectedImage) return;

        const hadImage = Boolean(selectedImage);
        let searchResult = null;

        clearUploadError();
        setSubmitting(true);

        // upload image if one was selected
        try {
            // send images through the Flask search API
            if (selectedImage) {
                const formData = new FormData();
                formData.append("image", selectedImage);
                formData.append("method", searchMethod ? searchMethod.value : "q_learning_b");

                let response;

                try {
                    response = await fetch("/api/search", {
                        method: "POST",
                        body: formData
                    });
                } catch(error) {
                    throw new Error("Couldn't connect to the search server.");
                }

                // try decoding server's JSON response
                let result;

                try {
                    result = await response.json();
                } catch (error) {
                    throw new Error("Server returned invalid response.");
                }

                // handle unsuccessful HTTP requests
                if (!response.ok || result.success === false) {
                    throw new Error(result.message || "Image search failed.");
                }

                // store successful search result
                searchResult = result;
            }

            // hide welcome screen after processing
            welcome.hidden = true;
            welcome.style.display = "none";

            // display user's text
            if (text)
                addMessage(text, "user");

            // display uploaded image
            if (selectedImage) {
                addImageMessage(selectedImage);
            }

            messageInput.value = "";

            // display search controller's response
            if (hadImage && searchResult) {
                let reply = searchResult.message;

                // show location & confidence if Waldo was detected
                if (searchResult.found && searchResult.detections.length > 0) {
                    const detection = searchResult.detections[0];

                    const centerX = Math.round((detection.x1 + detection.x2) / 2);
                    const centerY = Math.round((detection.y1 + detection.y2) / 2);
                    const confidence = (detection.confidence * 100).toFixed(1);

                    reply += `\nPossible location: (${centerX}, ${centerY})`;
                    reply += `\nConfidence: ${confidence}%`;
                }

                // make sure simulated results get shown differently
                if (searchResult.mock) {
                    reply = `Demo reply: ${reply}`;
                }

                // show number of regions examined
                if (searchResult.regions_examined != null) {
                    reply += `\nRegions examined: ${searchResult.regions_examined}`;
                }

                addMessage(reply, "assistant");

                // send separate annotated image from assistant
                if (searchResult.found && searchResult.detections.length > 0) {
                    addAnnotatedImageMessage(selectedImage, searchResult.detections);
                }
            } else {
                // text-only not implented through search API
                addMessage("Demo reply: Text-based AI chat isn't connected yet", "assistant");
            }

            // clear attachment after showing results
            if (hadImage) {
                clearSelectedImage();
            }
        } catch (error) {
            // preserve image & text in case we need to retry
            showUploadError(error.message || "An unexpected error occurred.");

            console.error("Chat submission failed:", error);
        } finally {
            // restore form controls
            setSubmitting(false);
        }
    });

    // Allow Enter to send, Shift + Enter for a new line
    messageInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            chatForm.requestSubmit();
        }
    });

    // Reset the current conversation
    newChatButton.addEventListener("click", () => {
        messages.replaceChildren(welcome);

        welcome.hidden = false;
        welcome.style.display = "";

        messageInput.value = "";
        clearSelectedImage();
        messageInput.focus();
});
    // =========================================================================
    // Correction UI - Allow users to correct Waldo detection locations
    // =========================================================================

    let currentSearchResult = null;
    let currentImageDimensions = null;

    // Store search result for later correction
    window.storeSearchResultForCorrection = (result, imageDimensions) => {
        currentSearchResult = result;
        currentImageDimensions = imageDimensions;
    };

    // Add correction button to annotated images
    function addCorrectionButton(annotatedImage, detection, imageId, imageWidth, imageHeight) {
        const button = document.createElement("button");
        button.textContent = "✏️ Correct Location";
        button.className = "correction-btn";
        button.style.position = "absolute";
        button.style.top = "10px";
        button.style.right = "10px";
        button.style.zIndex = "1000";
        button.style.padding = "8px 12px";
        button.style.border = "none";
        button.style.borderRadius = "4px";
        button.style.cursor = "pointer";
        button.style.fontSize = "14px";
        button.style.backgroundColor = "var(--accent)";
        button.style.color = "white";

        button.addEventListener("click", () => {
            showCorrectionModal(annotatedImage, detection, imageId, imageWidth, imageHeight);
        });

        annotatedImage.parentElement.style.position = "relative";
        annotatedImage.parentElement.appendChild(button);
    }

    // Show correction modal with grid overlay
    function showCorrectionModal(image, detection, imageId, imageWidth, imageHeight) {
        const modal = document.createElement("div");
        modal.className = "correction-modal";
        modal.style.position = "fixed";
        modal.style.top = "0";
        modal.style.left = "0";
        modal.style.width = "100%";
        modal.style.height = "100%";
        modal.style.backgroundColor = "rgba(0, 0, 0, 0.8)";
        modal.style.zIndex = "2000";
        modal.style.display = "flex";
        modal.style.alignItems = "center";
        modal.style.justifyContent = "center";

        const modalContent = document.createElement("div");
        modalContent.className = "correction-modal-content";
        modalContent.style.backgroundColor = "var(--surface)";
        modalContent.style.padding = "20px";
        modalContent.style.borderRadius = "8px";
        modalContent.style.maxWidth = "90%";
        modalContent.style.maxHeight = "90%";
        modalContent.style.overflow = "auto";
        modalContent.style.position = "relative";

        const title = document.createElement("h3");
        title.textContent = "Correct Waldo Location";
        title.style.marginTop = "0";
        title.style.marginBottom = "15px";

        // Create canvas with grid overlay
        const canvas = document.createElement("canvas");
        canvas.width = imageWidth;
        canvas.height = imageHeight;
        const ctx = canvas.getContext("2d");

        // Draw original image
        const img = new Image();
        img.onload = () => {
            ctx.drawImage(img, 0, 0);

            // Draw grid overlay (4x4 grid)
            const cellWidth = imageWidth / 4;
            const cellHeight = imageHeight / 4;

            ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
            ctx.lineWidth = 2;

            // Draw grid lines
            for (let i = 0; i <= 4; i++) {
                // Vertical lines
                ctx.beginPath();
                ctx.moveTo(i * cellWidth, 0);
                ctx.lineTo(i * cellWidth, imageHeight);
                ctx.stroke();

                // Horizontal lines
                ctx.beginPath();
                ctx.moveTo(0, i * cellHeight);
                ctx.lineTo(imageWidth, i * cellHeight);
                ctx.stroke();
            }

            // Draw original detection box
            ctx.strokeStyle = "#FF00FF";
            ctx.lineWidth = 4;
            ctx.strokeRect(
                detection.x1,
                detection.y1,
                detection.x2 - detection.x1,
                detection.y2 - detection.y1
            );

            // Draw cell labels
            ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
            ctx.font = "16px Arial";
            for (let row = 0; row < 4; row++) {
                for (let col = 0; col < 4; col++) {
                    const cellIndex = row * 4 + col;
                    ctx.fillText(
                        `C${cellIndex}`,
                        col * cellWidth + 5,
                        row * cellHeight + 20
                    );
                }
            }
        };

        img.src = image.src;

        // Add click handler to select grid cell
        canvas.addEventListener("click", (event) => {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;

            const clickX = (event.clientX - rect.left) * scaleX;
            const clickY = (event.clientY - rect.top) * scaleY;

            // Calculate which cell was clicked
            const cellWidth = imageWidth / 4;
            const cellHeight = imageHeight / 4;
            const clickedCell = Math.floor(clickY / cellHeight) * 4 + Math.floor(clickX / cellWidth);

            // Calculate new bounding box around the clicked cell center
            const cellCenterX = (Math.floor(clickX / cellWidth) + 0.5) * cellWidth;
            const cellCenterY = (Math.floor(clickY / cellHeight) + 0.5) * cellHeight;
            const boxSize = Math.min(cellWidth, cellHeight) * 0.6;

            const newBox = {
                x1: cellCenterX - boxSize / 2,
                y1: cellCenterY - boxSize / 2,
                x2: cellCenterX + boxSize / 2,
                y2: cellCenterY + boxSize / 2
            };

            submitCorrection(imageId, detection, newBox, clickedCell);
        });

        const instructions = document.createElement("p");
        instructions.textContent = "Click on the grid cell where Waldo should be located. The grid shows cell numbers (C0-C15).";
        instructions.style.marginBottom = "15px";
        instructions.style.color = "var(--muted)";

        const closeModalBtn = document.createElement("button");
        closeModalBtn.textContent = "Cancel";
        closeModalBtn.className = "correction-cancel-btn";
        closeModalBtn.style.marginTop = "15px";
        closeModalBtn.style.padding = "10px 20px";
        closeModalBtn.style.border = "none";
        closeModalBtn.style.borderRadius = "4px";
        closeModalBtn.style.cursor = "pointer";
        closeModalBtn.style.backgroundColor = "var(--surface-hover)";
        closeModalBtn.style.color = "var(--text)";

        closeModalBtn.addEventListener("click", () => {
            modal.remove();
        });

        modalContent.appendChild(title);
        modalContent.appendChild(instructions);
        modalContent.appendChild(canvas);
        modalContent.appendChild(closeModalBtn);
        modal.appendChild(modalContent);
        document.body.appendChild(modal);
    }

    // Submit correction to server
    async function submitCorrection(imageId, originalDetection, correctedBox, gridCell) {
        try {
            const response = await fetch("/api/feedback", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    image_id: imageId,
                    original_detection: originalDetection,
                    corrected_detection: correctedBox,
                    grid_cell: gridCell,
                    search_method: currentSearchResult?.search_method || "q_learning_b"
                })
            });

            const result = await response.json();

            if (result.success) {
                // Show success message
                const message = document.createElement("div");
                message.textContent = "✓ Correction saved! Thank you for your feedback.";
                message.style.position = "fixed";
                message.style.top = "20px";
                message.style.right = "20px";
                message.style.backgroundColor = "#34C759";
                message.style.color = "white";
                message.style.padding = "15px 25px";
                message.style.borderRadius = "4px";
                message.style.zIndex = "3000";
                message.style.animation = "fadeInOut 3s forwards";

                document.body.appendChild(message);

                setTimeout(() => message.remove(), 3000);

                // Remove modal
                document.querySelector(".correction-modal")?.remove();
            } else {
                throw new Error(result.message || "Failed to save correction");
            }
        } catch (error) {
            console.error("Feedback submission failed:", error);

            // Show error message
            const message = document.createElement("div");
            message.textContent = `✗ Error: ${error.message}`;
            message.style.position = "fixed";
            message.style.top = "20px";
            message.style.right = "20px";
            message.style.backgroundColor = "#FF3B30";
            message.style.color = "white";
            message.style.padding = "15px 25px";
            message.style.borderRadius = "4px";
            message.style.zIndex = "3000";

            document.body.appendChild(message);

            setTimeout(() => message.remove(), 3000);
        }
    }

    // Add CSS animation for success message
    const style = document.createElement("style");
    style.textContent = `
        @keyframes fadeInOut {
            0% { opacity: 0; transform: translateY(-20px); }
            10% { opacity: 1; transform: translateY(0); }
            90% { opacity: 1; transform: translateY(0); }
            100% { opacity: 0; transform: translateY(-20px); }
        }
    `;
    document.head.appendChild(style);
});
