/* Keep assessment submission disabled until Shiny confirms the latest profile. */
(() => {
  const page = ".tg-investigate";
  const form = scope => scope.querySelector(".tg-employee-fields");
  const runButton = scope => scope.querySelector("button[id$='-run_assessment']");
  const status = scope => scope.querySelector(".tg-profile-loading");

  function loadProfile(target) {
    const scope = target.closest(page);
    const button = runButton(scope);
    const mode = scope.querySelector("[id$='-template_mode'] input:checked").value;
    const employee = scope.querySelector("select[id$='-template_employee']").value;
    const revision = String(Number(scope.dataset.profileRevision || 0) + 1);
    const waitingForSelection = mode === "existing" && !employee;
    scope.dataset.profileRevision = revision;
    button.disabled = true;
    form(scope).inert = true;
    status(scope).textContent = waitingForSelection
      ? "Select an employee to load their profile."
      : "Loading employee profile…";
    status(scope).hidden = false;
    const prefix = button.id.slice(0, -"run_assessment".length);
    Shiny.setInputValue(prefix + "profile_request", {revision, mode, employee}, {priority: "event"});
  }

  $(document).on("change", page + " [id$='-template_mode'] input", event => loadProfile(event.target));
  $(document).on("change", page + " select[id$='-template_employee']", event => loadProfile(event.target));
  $(document).on("click", page + " button[id$='-reset']", event => loadProfile(event.currentTarget));

  $(document).on("shiny:value", page + " [id$='-profile_ready']", function (event) {
    const scope = this.closest(page);
    if (event.value !== scope.dataset.profileRevision) return;
    runButton(scope).disabled = false;
    form(scope).inert = false;
    status(scope).hidden = true;
  });
})();
