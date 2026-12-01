() => {
    // Only layout and selection feedback live here. Gradio handles all saves.
    if (window.annotationTask2Layout && window.annotationTask2Layout.destroy) {
        window.annotationTask2Layout.destroy();
    }

    let animationFrame = 0;
    let observed = [];
    let lastMeasurement = null;
    let destroyed = false;

    const number = (value, fallback = 0) => {
        const parsed = Number.parseFloat(value);
        return Number.isFinite(parsed) ? parsed : fallback;
    };

    function chooseLayout(count, width, height, metrics = {}) {
        const gap = metrics.gap == null ? 8 : metrics.gap;
        const imageGap = metrics.imageGap == null ? 4 : metrics.imageGap;
        const labelGap = metrics.labelGap == null ? 4 : metrics.labelGap;
        const padding = metrics.padding == null ? 4 : metrics.padding;
        const border = metrics.border == null ? 2 : metrics.border;
        const labelHeight = metrics.labelHeight == null ? 26 : metrics.labelHeight;
        const frame = 2 * (padding + border);
        let best = null;

        for (const orientation of ["vertical", "horizontal"]) {
            const horizontal = orientation === "horizontal";
            const imageColumns = horizontal ? 2 : 1;
            const imageRows = horizontal ? 1 : 2;
            for (let columns = 1; columns <= count; columns += 1) {
                const rows = Math.ceil(count / columns);
                const extraWidth = frame + (horizontal ? imageGap : 0);
                const extraHeight = frame + labelHeight + labelGap
                    + (horizontal ? 0 : imageGap);
                const sideByWidth = (width - (columns - 1) * gap
                    - columns * extraWidth) / (columns * imageColumns);
                const sideByHeight = (height - (rows - 1) * gap
                    - rows * extraHeight) / (rows * imageRows);
                const side = Math.floor(Math.min(sideByWidth, sideByHeight));
                if (side < 1) continue;
                const candidate = {
                    side, columns, rows, orientation,
                    cardWidth: imageColumns * side + extraWidth,
                    cardHeight: imageRows * side + extraHeight,
                };
                candidate.gridWidth = columns * candidate.cardWidth + (columns - 1) * gap;
                candidate.gridHeight = rows * candidate.cardHeight + (rows - 1) * gap;
                if (!best || side > best.side || (side === best.side
                    && Math.abs(columns - 5) < Math.abs(best.columns - 5))) {
                    best = candidate;
                }
            }
        }
        return best;
    }

    function visible(element) {
        if (!element || !element.getClientRects().length) return false;
        const style = getComputedStyle(element);
        return style.display !== "none" && style.visibility !== "hidden";
    }

    function measure(grid) {
        // gr.HTML adds an inner container with its own padding. Measure the
        // grid's actual containing block, not the outer component wrapper.
        const host = grid.parentElement;
        const viewport = window.visualViewport;
        const viewportLeft = viewport ? viewport.offsetLeft : 0;
        const viewportTop = viewport ? viewport.offsetTop : 0;
        const viewportWidth = viewport ? viewport.width : window.innerWidth;
        const viewportHeight = viewport ? viewport.height : window.innerHeight;
        const hostRect = host.getBoundingClientRect();
        const hostStyle = getComputedStyle(host);
        const gridRect = grid.getBoundingClientRect();
        const style = getComputedStyle(grid);
        const availableWidth = Math.max(1, Math.floor(Math.min(
            host.clientWidth - number(hostStyle.paddingLeft) - number(hostStyle.paddingRight),
            viewportLeft + viewportWidth - Math.max(hostRect.left, viewportLeft) - 8,
        )));
        const bottomElements = [...document.querySelectorAll(
            "#annotation-instruction, #annotation-hint, #annotation-nav, footer",
        )].filter(element => visible(element)
            && element.getBoundingClientRect().top >= gridRect.top
            && !grid.contains(element));
        const listedReserve = bottomElements.reduce((total, element) => {
            const elementStyle = getComputedStyle(element);
            return total + element.getBoundingClientRect().height
                + number(elementStyle.marginTop) + number(elementStyle.marginBottom);
        }, 0);
        // Count intrinsic spacing rather than a footer's viewport-pinned position.
        // Gradio stretches its main area to fill the viewport; treating that blank
        // area as reserved space would repeatedly shrink the grid on each resize.
        let trailingSpacing = 0;
        for (let child = grid, ancestor = grid.parentElement; ancestor;
             child = ancestor, ancestor = ancestor.parentElement) {
            const ancestorStyle = getComputedStyle(ancestor);
            trailingSpacing += number(ancestorStyle.paddingBottom)
                + number(ancestorStyle.borderBottomWidth)
                + number(ancestorStyle.marginBottom);
            if (ancestorStyle.display === "flex" || ancestorStyle.display === "grid") {
                let following = 0;
                for (let sibling = child.nextElementSibling; sibling;
                     sibling = sibling.nextElementSibling) {
                    if (!visible(sibling)) continue;
                    const position = getComputedStyle(sibling).position;
                    if (position !== "absolute" && position !== "fixed") following += 1;
                }
                trailingSpacing += following * number(ancestorStyle.rowGap);
            }
        }
        const reserve = listedReserve + trailingSpacing + 24;
        const availableHeight = Math.max(1, Math.floor(
            viewportTop + viewportHeight - Math.max(gridRect.top, viewportTop + 4) - reserve,
        ));
        const metrics = {
            gap: number(style.getPropertyValue("--pair-gap"), 8),
            imageGap: number(style.getPropertyValue("--pair-image-gap"), 4),
            labelGap: number(style.getPropertyValue("--pair-label-gap"), 4),
            padding: number(style.getPropertyValue("--pair-card-padding"), 4),
            border: number(style.getPropertyValue("--pair-border"), 2),
            labelHeight: number(style.getPropertyValue("--pair-label-height"), 26),
        };
        return { availableWidth, availableHeight, reserve, gridTop: gridRect.top,
                 viewportWidth, viewportHeight, metrics, host, bottomElements };
    }

    function setStyle(element, name, value) {
        if (element.style.getPropertyValue(name) !== value) {
            element.style.setProperty(name, value);
        }
    }

    function setSelection(grid, label) {
        for (const card of grid.querySelectorAll(".pair-card")) {
            const selected = card.dataset.label === label;
            card.classList.toggle("is-selected", selected);
            const button = card.querySelector(".pair-label");
            if (button) button.setAttribute("aria-pressed", String(selected));
        }
    }

    const resizeObserver = new ResizeObserver(() => refresh());

    function observe(elements) {
        const next = [...new Set(elements.filter(Boolean))];
        if (next.length === observed.length && next.every((element, i) => element === observed[i])) {
            return;
        }
        resizeObserver.disconnect();
        for (const element of next) resizeObserver.observe(element);
        observed = next;
    }

    function layout() {
        animationFrame = 0;
        if (destroyed) return;
        const app = document.getElementById("annotation-app");
        const grid = app && app.querySelector(".task2-grid");
        if (app) app.classList.toggle("task2-active", Boolean(grid));
        if (!grid) {
            observe(app ? [app] : []);
            lastMeasurement = null;
            return;
        }
        const measurements = measure(grid);
        const count = grid.querySelectorAll(":scope > .pair-card").length;
        const best = chooseLayout(count, measurements.availableWidth,
                                  measurements.availableHeight, measurements.metrics);
        observe([app, measurements.host, ...measurements.bottomElements]);
        if (!best) {
            // Keep the cards readable if the viewport has no usable image area.
            grid.dataset.layoutFits = "false";
            return;
        }
        setStyle(grid, "--pair-side", `${best.side}px`);
        setStyle(grid, "--pair-columns", String(best.columns));
        setStyle(grid, "--pair-rows", String(best.rows));
        setStyle(grid, "--pair-card-width", `${best.cardWidth}px`);
        setStyle(grid, "--pair-grid-width", `${best.gridWidth}px`);
        Object.assign(grid.dataset, {
            layoutSide: String(best.side),
            layoutColumns: String(best.columns),
            layoutRows: String(best.rows),
            layoutOrientation: best.orientation,
            layoutAvailableWidth: String(measurements.availableWidth),
            layoutAvailableHeight: String(measurements.availableHeight),
            layoutFits: "true",
        });
        lastMeasurement = { ...best, availableWidth: measurements.availableWidth,
            availableHeight: measurements.availableHeight, reserve: measurements.reserve,
            gridTop: measurements.gridTop };
    }

    function refresh() {
        if (!destroyed && !animationFrame) animationFrame = requestAnimationFrame(layout);
    }

    function onClick(event) {
        const button = event.target.closest
            ? event.target.closest(".task2-grid .pair-label") : null;
        if (!button || button.disabled) return;
        const grid = button.closest(".task2-grid");
        if (button.dataset.pageContext !== grid.dataset.pageContext) return;
        setSelection(grid, button.dataset.label);
    }

    const mutationObserver = new MutationObserver(refresh);
    mutationObserver.observe(document.documentElement, { childList: true, subtree: true });
    document.addEventListener("click", onClick);
    window.addEventListener("resize", refresh, { passive: true });
    if (window.visualViewport) {
        window.visualViewport.addEventListener("resize", refresh, { passive: true });
        window.visualViewport.addEventListener("scroll", refresh, { passive: true });
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(refresh);

    window.annotationTask2Layout = {
        refresh, measure, chooseLayout, setSelection,
        get last() { return lastMeasurement; },
        destroy() {
            destroyed = true;
            cancelAnimationFrame(animationFrame);
            mutationObserver.disconnect();
            resizeObserver.disconnect();
            document.removeEventListener("click", onClick);
            window.removeEventListener("resize", refresh);
            if (window.visualViewport) {
                window.visualViewport.removeEventListener("resize", refresh);
                window.visualViewport.removeEventListener("scroll", refresh);
            }
        },
    };
    refresh();
}
