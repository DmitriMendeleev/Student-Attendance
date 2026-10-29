# Project Viva Q&A

**1. Q: Does this system "train" an AI model on the students' faces? (fingerprinting-not-training)**
A: No. We are not training or fine-tuning any neural networks. We are using a pre-trained model (SFace) as a feature extractor to map face crops into a 128-dimensional embedding space. This is "fingerprinting" (extracting a static representation), not training.

**2. Q: Explain the difference between Face Detection and Face Recognition in this pipeline. (detection-vs-recognition)**
A: Detection (handled by YuNet) is the task of finding *where* a face is in an image (bounding boxes). Recognition (handled by SFace) is the task of identifying *who* the face belongs to by comparing its 128-d embedding to the gallery.

**3. Q: Why did we choose a batch-processing architecture over a real-time kiosk? (batch-vs-kiosk)**
A: A real-time kiosk creates bottlenecks as students queue up, relies heavily on constant connectivity or powerful edge hardware, and disrupts the flow of a classroom. Ambient batch processing allows photos to be taken passively during the lecture and processed later, ensuring zero friction for the students.

**4. Q: Why is margin thresholding (score - second_best) necessary alongside a raw similarity threshold? (margin-vs-raw)**
A: A raw similarity threshold ensures the face looks like the claimed identity. The margin threshold ensures it does *not* look like anyone else. This dual-gate protects against lookalikes or identical twins by requiring a decisive gap between the best and second-best matches.

**5. Q: How does the margin calculation interact with the 5-shot enrollment (max-over-5 margin coupling)?**
A: Since we keep 5 separate template embeddings per student rather than averaging them, we calculate the max similarity to each student's templates. The margin is the difference between the absolute highest similarity (the matched student) and the maximum similarity among *all templates of all other students*. This prevents a "lucky" angle on an impostor's template from bypassing the margin.

**6. Q: Describe the empirical calibration loop and the measured delta from synthetic to real data.**
A: We first bootstrapped the thresholds using synthetic augmentations to establish a baseline. In Phase 7, we calibrated using true cross-identity distributions mined from real session attendance and rejected faces. The shift (Delta) from synthetic to real revealed a Genuine Mean Shift (Δμ) of -0.0563 and an Impostor Mean Shift (Δμ) of -0.0879, allowing us to tighten the threshold to 0.8100 (+0.02 vs Synthetic).

**7. Q: What is the TAR vs. FAR objective, and how does it relate to the gallery ceiling? (TAR-vs-FAR objective citing the grid-ceiling bug)**
A: Our optimization objective is to maximize the True Accept Rate (TAR) subject to a False Accept Rate (FAR) $\le$ 1%. During development, we encountered a "grid-ceiling bug" where synthetic impostor scores could artificially cluster, creating an impassable gallery ceiling. The strict FAR limit anchors our threshold above this impostor ceiling, ensuring safety over sheer acceptance volume.

**8. Q: What is the "degenerate-gallery" bug?**
A: If the same physical person is enrolled under multiple different identities (e.g., test profiles or duplicates), their cross-identity similarity approaches 1.0. This degenerate state destroys the margin calculation (margin drops to ~0) because the best and second-best matches are the same person, causing the system to reject all their matches.

**9. Q: Why does the system strictly separate "sessions" from "dates"? (sessions-vs-dates)**
A: Dates are not unique identifiers for classes. A course might have multiple distinct lectures, labs, or exams on the same calendar day. Sessions represent discrete attendance events, decoupled from dates to handle multi-session days properly.

**10. Q: What are the liveness limitations of this system, and what is the honest mitigation? (liveness limitation + honest mitigation)**
A: This 2D static pipeline cannot perform liveness detection—it can be spoofed by a high-res printed photo or tablet screen. The honest mitigation is the human-in-the-loop: photos are taken ambiently in the classroom, meaning a student would have to physically hold up a life-sized photo of their absent friend during a lecture, which is socially prohibitive and easily spotted by the professor.

**11. Q: Detail the system's privacy chain regarding raw biometric data.**
A: Raw enrollment photos are processed once into 128-d float32 arrays (embeddings) and small thumbnails, and can then be securely archived or deleted. The system operates 100% offline using SQLite. Session photos are processed, attendance is derived, and the photos are discarded. No biometrics are ever transmitted to third-party cloud APIs.

**12. Q: How does this system compare to GPS Geofencing or BLE Beacons for proving presence? (proximity-vs-presence)**
A: GPS and BLE prove *proximity* of a device, not the *presence* of a student. Devices can be handed to friends or location data spoofed via software. Facial recognition explicitly proves the physical presence of the enrolled individual.

**13. Q: How does the system prevent float32 max artifact issues?**
A: When computing cosine similarity, float32 precision can yield values like `1.0000002384`. We explicitly clip similarities to `1.0` in the calibration pipeline to ensure valid distributions and prevent edge-case logic failures.

**14. Q: Why do we enforce `PRAGMA foreign_keys = ON;` in SQLite?**
A: SQLite does not enforce foreign keys by default. Enforcing it guarantees referential integrity, allowing us to safely use `ON DELETE CASCADE`. If a student is removed, their embeddings, attendance records, and reviews are automatically purged.

**15. Q: Why doesn't the database have an "ABSENT" status recorded in the `attendance` table?**
A: Attendance is an event-driven positive action (`PRESENT`). Absences are a derived state: `Enrolled Students - Present Students - Needs Review Candidates`. This prevents database bloat and ensures the logic remains dynamic.

**16. Q: Why does student-level margin calculation prevent false accepts compared to template-level margin? (student-level-margin)**
A: When each student has multi-shot enrollments (e.g., 5 templates per student), template-level margin compares the top template score to the second-highest template score across the entire matrix. If the top two templates both belong to the *same* candidate student (e.g., shot 1 gives 0.85 and shot 2 gives 0.84), a template-level margin would be a minuscule 0.01, falsely rejecting a valid match. Conversely, an impostor matching one template might slip past if second-place templates are neglected. Student-level margin aggregates by computing the maximum similarity per distinct student first: $S_i = \max_j(\text{sim}(q, t_{ij}))$, and then takes the margin between Student Top-1 and Student Top-2: $m = S_{\text{best}} - S_{\text{second\_best}}$. This guarantees that the margin strictly measures separation against the closest *competing identity* in the gallery.

**17. Q: How does tiled sliding-window YuNet solve downsampling loss on 4K classroom images? (tiled-yunet-recovery)**
A: Standard face detectors resize entire images down to small network input tensors (e.g., $320 \times 320$ or $640 \times 640$). When a $3840 \times 2160$ (4K) classroom photo containing 40+ students is downsampled to $320 \times 320$, the spatial resolution drops by a factor of 12. A student face measuring $36 \times 36$ pixels in the original photo shrinks down to $3 \times 3$ pixels—below the receptive field limit of CNN anchors. Tiled sliding-window YuNet partitions the 4K frame into overlapping $1024 \times 1024$ tiles with 20% overlap. Each tile is processed at near-native resolution, preserving subtle facial features. Bounding boxes and landmarks are mapped back to absolute frame coordinates, and boundary duplicates are merged via global Non-Maximum Suppression (NMS IoU 0.45). This rescued +14.4% of previously missed faces in empirical classroom benchmarks.

**18. Q: Why does MobileFaceNet-ArcFace 512-d additive angular margin outperform SFace 128-d? (arcface-vs-sface)**
A: SFace operates in a 128-dimensional embedding space using conventional margin loss, which exhibits higher impostor cross-talk and an empirical impostor noise floor near ~0.70 in dense galleries. ArcFace (Additive Angular Margin Loss) penalizes the geodesic angle on the hypersphere directly: $L = -\log \frac{e^{s \cos(\theta_{y_i} + m)}}{e^{s \cos(\theta_{y_i} + m)} + \sum_{j \neq y_i} e^{s \cos\theta_j}}$, where $m = 0.5$ radians and scale $s = 64$. By enforcing angular margins directly in spherical coordinates, ArcFace drives intra-class features into extremely compact clusters while maximizing inter-class angular separation. In 512-dimensional hyperspherical space ($\mathbb{S}^{511}$), orthogonal volume expands exponentially. In empirical benchmarks, ArcFace reduced the mean impostor cosine similarity to 0.1219 ($\sigma = 0.0868$) with a noise floor of 0.3822 and an absolute peak impostor of 0.4678, allowing an operating threshold of 0.5000 with 0% false accepts.

**19. Q: How does negative evidence from review rejections block recurring impostors? (negative-evidence-suppression)**
A: When a professor rejects an erroneous match in the review dashboard, the extracted 512-d feature vector of that rejected crop is persisted in the `rejected_faces` table with an audit reason. In subsequent batch recognition runs, query faces are compared not only against the enrollment gallery but also against the negative evidence feedstock. If a query face exhibits high similarity to a previously rejected impostor face, it is immediately suppressed from automated acceptance and flagged directly to review. This prevents chronic misidentifications of lookalikes, background artifacts, or persistent non-enrolled attendees without requiring model retraining.

**20. Q: Why was Operating System Full-Disk Encryption (FDE) chosen over SQLCipher for template encryption? (fde-vs-sqlcipher)**
A: SQLCipher operates at the page level inside SQLite by compiling a custom C library with OpenSSL. In an edge-first, cross-platform Python deployment, SQLCipher introduces brittle native compilation toolchain dependencies (breaking pure standard library `sqlite3`), degrades vector BLOB read/write throughput by 15% to 30% during batched GEMV gallery loading, and leaves decrypted database encryption keys exposed in user-space process RAM during execution. In contrast, OS Full-Disk Encryption (macOS FileVault with Apple Silicon Secure Enclave; Linux LUKS with dm-crypt AES-XTS-256) leverages dedicated hardware cryptographic accelerators inside the CPU/SoC. It provides transparent, line-rate NVMe controller encryption at rest with zero runtime CPU overhead, zero external Python/C dependencies, and total physical theft protection whenever the edge host machine is powered off or locked.
