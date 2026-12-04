document.addEventListener("DOMContentLoaded", () => {
    if (typeof gsap === "undefined") {
        console.warn("[GSAP] Running in default mode.");
        return;
    }

    console.log("[GSAP] Engine initialized successfully.");

    // Subtle gentle slide without zero-opacity freeze
    gsap.from(".page-header", { y: -8, duration: 0.35, ease: "power2.out" });
    gsap.from(".upload-zone", { y: 10, duration: 0.4, ease: "power2.out" });

    // Watch for Report
    const reportSection = document.getElementById("report");
    const heroValueEl = document.getElementById("listen-proxy");

    if (reportSection && heroValueEl) {
        let hasAnimated = false;

        const observer = new MutationObserver(() => {
            const isVisible = !reportSection.hasAttribute("hidden") && reportSection.offsetParent !== null;

            if (isVisible && !hasAnimated) {
                hasAnimated = true;

                gsap.from("#report .panel", {
                    y: 12,
                    duration: 0.4,
                    stagger: 0.08,
                    ease: "power2.out"
                });

                // Rolling counter for Future Listen Potential
                const rawVal = heroValueEl.textContent.trim().replace(/,/g, '');
                const targetScore = parseFloat(rawVal);

                if (!isNaN(targetScore) && targetScore > 0) {
                    const counter = { val: 0 };
                    const formatter = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });

                    gsap.to(counter, {
                        val: targetScore,
                        duration: 1.1,
                        ease: "power2.out",
                        onUpdate: () => {
                            heroValueEl.textContent = formatter.format(Math.round(counter.val));
                        }
                    });

                    gsap.from(heroValueEl, {
                        scale: 0.94,
                        duration: 0.5,
                        ease: "back.out(1.4)"
                    });
                }
            } else if (!isVisible) {
                hasAnimated = false;
            }
        });

        observer.observe(reportSection, { attributes: true, childList: true, subtree: true });
    }
});