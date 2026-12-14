const count = new Intl.NumberFormat("en-US");
const currency = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});
const percent = new Intl.NumberFormat("en-US", {
  style: "percent",
  maximumFractionDigits: 1,
});

function find(id) {
  return document.getElementById(id);
}

function renderPolicy(name, decision, sampleSize, cost) {
  find("approved-" + name).textContent = count.format(decision.approved);
  find("rate-" + name).textContent = percent.format(decision.approved / sampleSize);
  find("defaults-" + name).textContent = count.format(decision.defaults);
  find("cost-" + name).textContent = currency.format(cost);
}

async function start() {
  const status = find("policy-status");
  try {
    const response = await fetch(new URL("./policy-data.json", import.meta.url));
    if (!response.ok) throw new Error("Unable to load portfolio results.");
    const { loans, cutoffs } = await response.json();
    const inputs = ["cutoff-a", "cutoff-b", "loss"].map(find);
    const outputs = ["cutoff-a-value", "cutoff-b-value", "loss-value"].map(find);

    find("policy-intro").textContent =
      "Two cutoffs applied to the same " + count.format(loans) +
      " held-out resolved LendingClub loans. Each policy approves scores below its cutoff.";

    function render() {
      const [cutoffA, cutoffB, loss] = inputs.map((input, index) => {
        const value = input.valueAsNumber;
        input.setAttribute("aria-valuetext", String(value) + " percent");
        outputs[index].textContent = percent.format(value / 100);
        return value;
      });
      const policyA = cutoffs[cutoffA];
      const policyB = cutoffs[cutoffB];
      const costA = policyA.defaultPrincipal * (loss / 100) + policyA.forgoneInterest;
      const costB = policyB.defaultPrincipal * (loss / 100) + policyB.forgoneInterest;
      renderPolicy("a", policyA, loans, costA);
      renderPolicy("b", policyB, loans, costB);

      const approvalChange = policyB.approved - policyA.approved;
      const switched = Math.abs(approvalChange);
      const defaults = Math.abs(policyB.defaults - policyA.defaults);
      const costChange = costB - costA;
      const decisionDirection = approvalChange > 0 ? " more " : " fewer ";
      find("decision-difference").textContent = switched
        ? count.format(switched) + decisionDirection + (switched === 1 ? "loan approved." : "loans approved.")
        : "The two policies approve the same loans.";
      find("default-difference").textContent = switched
        ? count.format(defaults) + " of " + count.format(switched) + " loans that switch decisions defaulted."
        : "No loans switch decisions.";
      find("cost-difference").textContent = Math.abs(costChange) < 0.5
        ? "Modeled costs match to the nearest dollar."
        : currency.format(Math.abs(costChange)) + (costChange > 0 ? " higher" : " lower") + " modeled cost.";
    }

    render();
    inputs.forEach((input) => input.addEventListener("input", render));
    find("policy-workspace").hidden = false;
    status.hidden = true;
  } catch (error) {
    status.textContent = "The historical comparison could not load. Refresh to try again.";
    console.error(error);
  }
}

start();
