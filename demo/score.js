function calibrate(raw, { x, y }) {
    if (raw <= x[0]) return y[0];
    if (raw >= x.at(-1)) return y.at(-1);
    let lower = 0;
    let upper = x.length - 1;
    while (upper - lower > 1) {
        const middle = Math.floor((lower + upper) / 2);
        if (raw < x[middle]) upper = middle;
        else lower = middle;
    }
    const fraction = (raw - x[lower]) / (x[upper] - x[lower]);
    return y[lower] + fraction * (y[upper] - y[lower]);
}

export function score(bundle, preset, inputs) {
    const { loan_amnt: principal, annual_inc: income, int_rate: interest } = inputs;
    const fixed = bundle.presets[preset].features;
    const term = fixed.term_months;
    const monthlyRate = interest / 1200;
    const payment = monthlyRate > 0
        ? principal * monthlyRate / -Math.expm1(-term * Math.log1p(monthlyRate))
        : principal / term;
    const features = {
        ...fixed, ...inputs, installment: payment,
        loan_to_income: principal / income,
        installment_to_monthly_income: payment / (income / 12),
        revol_bal_to_income: fixed.revol_bal / income,
        log_annual_inc: Math.log1p(income),
    };
    const values = bundle.columns.map((column) => features[column]);
    let margin = 0;
    for (let node of bundle.trees) {
        while (Array.isArray(node)) {
            const [column, threshold, left, right] = node;
            node = values[column] <= threshold ? left : right;
        }
        margin += node;
    }
    const raw = 1 / (1 + Math.exp(-margin));
    return { raw, probability: calibrate(raw, bundle.calibration), payment };
}

const dollars = new Intl.NumberFormat("en-US", {
    style: "currency", currency: "USD", maximumFractionDigits: 0,
});
const paymentDollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const numbers = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

function formatInput(value, unit) {
    if (unit === "usd") return dollars.format(value);
    if (unit === "percent") return `${numbers.format(value)}%`;
    return numbers.format(value);
}

function renderScore(section, bundle) {
    section.innerHTML = `
        <h2 id="score-title">Score a sample loan</h2>
        <p>Choose a synthetic borrower and change the loan inputs to see the model update.</p>
        <div class="score-preset" role="group" aria-label="Sample loans"></div>
        <div class="score-layout">
            <div class="score-controls"></div>
            <div class="score-result">
                <p>Estimated probability of default</p>
                <strong class="score-risk" aria-live="polite"></strong>
                <div class="score-track" aria-hidden="true"><span></span></div>
                <dl class="score-details">
                    <div><dt>Monthly payment</dt><dd class="score-payment"></dd></div>
                    <div><dt>Preset grade and term</dt><dd class="score-context"></dd></div>
                </dl>
            </div>
        </div>`;
    const controls = new Map();
    for (const [key, [label, min, max, step, unit]] of Object.entries(bundle.controls)) {
        const field = document.createElement("div");
        const id = `loan-${key}`;
        field.innerHTML = `
            <div class="score-value"><label for="${id}"></label><span aria-hidden="true"></span></div>
            <input id="${id}" type="range" min="${min}" max="${max}" step="${step}">`;
        field.querySelector("label").textContent = label;
        const input = field.querySelector("input");
        controls.set(key, { input, unit, value: field.querySelector("span") });
        field.className = "score-control";
        input.addEventListener("input", update);
        section.querySelector(".score-controls").append(field);
    }

    let selected = bundle.default;
    const buttons = new Map();
    for (const name of Object.keys(bundle.presets)) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = name;
        button.addEventListener("click", () => select(name));
        section.querySelector(".score-preset").append(button);
        buttons.set(name, button);
    }

    function update() {
        const values = {};
        for (const [key, { input, value, unit }] of controls) {
            values[key] = input.valueAsNumber;
            const formatted = formatInput(values[key], unit);
            value.textContent = formatted;
            input.setAttribute("aria-valuetext", formatted);
        }
        const { probability, payment } = score(bundle, selected, values);
        const risk = `${(100 * probability).toFixed(1)}%`;
        section.querySelector(".score-risk").textContent = risk;
        section.querySelector(".score-track span").style.width = risk;
        section.querySelector(".score-payment").textContent = paymentDollars.format(payment);
        const { grade, term } = bundle.presets[selected];
        section.querySelector(".score-context").textContent = `${grade} · ${term} months`;
    }

    function select(name) {
        selected = name;
        for (const [profile, button] of buttons) {
            button.setAttribute("aria-pressed", String(name === profile));
        }
        for (const [key, { input }] of controls) input.value = bundle.presets[name].inputs[key];
        update();
    }

    select(selected);
}

async function loadScore(section) {
    try {
        const response = await fetch(new URL("./score-data.json", import.meta.url));
        if (!response.ok) throw new Error(`Model request returned ${response.status}`);
        renderScore(section, await response.json());
    } catch (error) {
        console.error(error);
        section.innerHTML = `<h2 id="score-title">Score a sample loan</h2>
            <p role="alert">The scoring model could not load. Try refreshing the page.</p>`;
    }
}

if (typeof document !== "undefined") {
    const section = document.getElementById("score");
    if (section) void loadScore(section);
}
