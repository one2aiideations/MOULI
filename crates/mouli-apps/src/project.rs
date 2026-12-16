//! The Project application: tasks, dependencies, the kanban board and the critical path, as
//! governed capabilities over the `mouli-project` model.
//!
//! A project or task can be named by its id, by a unique start of its id, or (for a project) by
//! its name. Nothing here deletes anything.

use mouli_interface::{Application, Call, CapabilitySpec, Error, Output, Result, Risk};
use mouli_project::model::{Project, Store, Task};
use mouli_project::schedule::{critical_path, kanban_groups, KANBAN_COLUMNS};
use mouli_project::ProjectError;
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

/// The project data shared with the screens.
pub type SharedProject = Rc<RefCell<Store>>;

/// Most tasks one project may hold through this application.
pub const MAX_TASKS: usize = 5000;
const MAX_TEXT: usize = 200;

/// The Project application.
pub struct ProjectApp {
    store: SharedProject,
}

impl ProjectApp {
    /// A new, empty store.
    #[must_use]
    pub fn new_store() -> SharedProject {
        Rc::new(RefCell::new(Store::default()))
    }

    /// The application over `store`.
    #[must_use]
    pub fn new(store: SharedProject) -> Self {
        Self { store }
    }
}

fn fail(e: ProjectError) -> Error {
    match e {
        ProjectError::NotFound(m) => Error::NotFound(m),
        ProjectError::Invalid(m) => Error::Invalid(m),
        other => Error::Handler(other.to_string()),
    }
}

fn arg<'a>(call: &'a Call, key: &str) -> Result<&'a str> {
    let v = call.args.get(key).map_or("", |s| s.trim());
    if v.is_empty() {
        return Err(Error::Invalid(format!("{key} is required")));
    }
    if v.chars().count() > MAX_TEXT {
        return Err(Error::Invalid(format!("{key} is too long")));
    }
    Ok(v)
}

fn project<'a>(store: &'a Store, key: &str) -> Result<&'a Project> {
    if let Some(p) = store.projects.iter().find(|p| p.id == key) {
        return Ok(p);
    }
    let lower = key.to_lowercase();
    let mut hits = store
        .projects
        .iter()
        .filter(|p| p.name.to_lowercase() == lower || p.id.starts_with(key));
    match (hits.next(), hits.next()) {
        (Some(p), None) => Ok(p),
        (Some(_), Some(_)) => Err(Error::Invalid(format!(
            "{key} matches more than one project"
        ))),
        _ => Err(Error::NotFound(format!("project {key}"))),
    }
}

fn task<'a>(store: &'a Store, key: &str) -> Result<&'a Task> {
    if let Some(t) = store.tasks.iter().find(|t| t.id == key) {
        return Ok(t);
    }
    let mut hits = store.tasks.iter().filter(|t| t.id.starts_with(key));
    match (hits.next(), hits.next()) {
        (Some(t), None) => Ok(t),
        (Some(_), Some(_)) => Err(Error::Invalid(format!("{key} matches more than one task"))),
        _ => Err(Error::NotFound(format!("task {key}"))),
    }
}

/// A short form of an id: enough to tell tasks apart in a list.
fn short(id: &str) -> &str {
    &id[..id.len().min(8)]
}

impl Application for ProjectApp {
    fn name(&self) -> &str {
        "project"
    }

    fn capabilities(&self) -> Vec<CapabilitySpec> {
        vec![
            CapabilitySpec::new("project.list", "list the projects", Risk::Read),
            CapabilitySpec::new("project.add", "add a project (name=Launch)", Risk::Write)
                .requires(&["name"]),
            CapabilitySpec::new(
                "project.task.add",
                "add a task (project=Launch title=\"Write copy\")",
                Risk::Write,
            )
            .requires(&["project", "title"]),
            CapabilitySpec::new(
                "project.task.list",
                "list a project's tasks (project=Launch)",
                Risk::Read,
            )
            .requires(&["project"]),
            CapabilitySpec::new(
                "project.task.move",
                "move a task to a column (task=ID status=Done)",
                Risk::Write,
            )
            .requires(&["task", "status"]),
            CapabilitySpec::new(
                "project.task.depend",
                "make a task wait for another (task=ID on=ID)",
                Risk::Write,
            )
            .requires(&["task", "on"]),
            CapabilitySpec::new(
                "project.board",
                "the kanban board (project=Launch)",
                Risk::Read,
            )
            .requires(&["project"]),
            CapabilitySpec::new(
                "project.schedule",
                "the critical path and slack (project=Launch)",
                Risk::Read,
            )
            .requires(&["project"]),
            CapabilitySpec::new(
                "project.progress",
                "progress, effort and cost (project=Launch)",
                Risk::Read,
            )
            .requires(&["project"]),
        ]
    }

    fn invoke(&mut self, call: &Call) -> Result<Output> {
        let mut store = self.store.borrow_mut();
        let text = match call.capability.as_str() {
            "project.list" => {
                if store.projects.is_empty() {
                    "no projects".to_string()
                } else {
                    store
                        .projects
                        .iter()
                        .map(|p| {
                            format!(
                                "{}  {}  [{}]  {} task(s)",
                                short(&p.id),
                                p.name,
                                p.status,
                                store.tasks.iter().filter(|t| t.project_id == p.id).count()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "project.add" => {
                let id = store.add_project(arg(call, "name")?).map_err(fail)?;
                format!("added project {}", short(&id))
            }
            "project.task.add" => {
                let pid = project(&store, arg(call, "project")?)?.id.clone();
                if store.tasks.iter().filter(|t| t.project_id == pid).count() >= MAX_TASKS {
                    return Err(Error::Limit(format!(
                        "a project holds at most {MAX_TASKS} tasks"
                    )));
                }
                let id = store.add_task(&pid, arg(call, "title")?).map_err(fail)?;
                format!("added task {}", short(&id))
            }
            "project.task.list" => {
                let pid = project(&store, arg(call, "project")?)?.id.clone();
                let tasks = store.project_tasks(&pid);
                if tasks.is_empty() {
                    "no tasks".to_string()
                } else {
                    tasks
                        .iter()
                        .map(|t| format!("{}  [{}]  {}", short(&t.id), t.status, t.title))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "project.task.move" => {
                let id = task(&store, arg(call, "task")?)?.id.clone();
                let status = arg(call, "status")?;
                store.update_task_status(&id, status).map_err(fail)?;
                format!("task {} is now {status}", short(&id))
            }
            "project.task.depend" => {
                let id = task(&store, arg(call, "task")?)?.id.clone();
                let on = task(&store, arg(call, "on")?)?.id.clone();
                store.add_dependency(&id, &on).map_err(fail)?;
                format!("task {} now waits for {}", short(&id), short(&on))
            }
            "project.board" => {
                let pid = project(&store, arg(call, "project")?)?.id.clone();
                let mut out = String::new();
                for (col, tasks) in kanban_groups(&store.project_tasks(&pid)) {
                    let _ = writeln!(out, "{col} ({})", tasks.len());
                    for t in tasks {
                        let _ = writeln!(out, "  {}  {}", short(&t.id), t.title);
                    }
                }
                out.trim_end().to_string()
            }
            "project.schedule" => {
                let pid = project(&store, arg(call, "project")?)?.id.clone();
                let tasks = store.project_tasks(&pid);
                let plan = critical_path(&tasks).map_err(fail)?;
                if plan.is_empty() {
                    "no tasks".to_string()
                } else {
                    tasks
                        .iter()
                        .zip(&plan)
                        .map(|(t, r)| {
                            format!(
                                "{}{}  {}h-{}h  float {}h  {}",
                                if r.critical { "* " } else { "  " },
                                short(&t.id),
                                r.earliest_start,
                                r.earliest_finish,
                                r.total_float,
                                t.title
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "project.progress" => {
                let p = project(&store, arg(call, "project")?)?;
                let id = p.id.clone();
                let name = p.name.clone();
                format!(
                    "{name}: {:.0}% done, {}h of effort, cost {:.2}",
                    store.calculate_progress(&id),
                    store.effort_hours(&id),
                    store.calculate_cost(&id)
                )
            }
            other => return Err(Error::NotFound(format!("capability {other}"))),
        };
        Ok(Output {
            text,
            artifacts: vec![],
        })
    }
}

/// The columns a task can be moved to, in order.
#[must_use]
pub fn columns() -> &'static [&'static str] {
    &KANBAN_COLUMNS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::register_project;
    use mouli_interface::{Permissions, Policy, Reply, Workspace};
    use std::collections::BTreeMap;

    fn setup() -> (Workspace, SharedProject, String) {
        let mut ws = Workspace::new(Policy::default(), Default::default()).unwrap();
        let store = register_project(&mut ws).unwrap();
        ws.add_role(Permissions::new("pm", &["project.*"]));
        ws.add_role(Permissions::new(
            "viewer",
            &["project.list", "project.board"],
        ));
        let s = ws.open_session("acme", "pat", "pm").unwrap();
        (ws, store, s)
    }

    fn run(ws: &mut Workspace, s: &str, cap: &str, a: &[(&str, &str)]) -> Result<String> {
        let args: BTreeMap<String, String> = a
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        match ws.call("acme", s, cap, args)? {
            Reply::Done(o) => Ok(o.text),
            other => panic!("unexpected {other:?}"),
        }
    }

    fn first_id(text: &str) -> String {
        text.rsplit(' ').next().unwrap().to_string()
    }

    #[test]
    fn a_project_runs_from_tasks_to_a_critical_path_through_the_gate() {
        let (mut ws, store, s) = setup();
        run(&mut ws, &s, "project.add", &[("name", "Launch")]).unwrap();
        let a = first_id(
            &run(
                &mut ws,
                &s,
                "project.task.add",
                &[("project", "launch"), ("title", "Design")],
            )
            .unwrap(),
        );
        let b = first_id(
            &run(
                &mut ws,
                &s,
                "project.task.add",
                &[("project", "Launch"), ("title", "Build")],
            )
            .unwrap(),
        );
        run(
            &mut ws,
            &s,
            "project.task.depend",
            &[("task", &b), ("on", &a)],
        )
        .unwrap();
        {
            let mut st = store.borrow_mut();
            for t in &mut st.tasks {
                t.estimated_hours = if t.title == "Design" { 2.0 } else { 3.0 };
            }
        }
        let plan = run(&mut ws, &s, "project.schedule", &[("project", "Launch")]).unwrap();
        assert!(
            plan.contains("* ") && plan.contains("Design") && plan.contains("Build"),
            "{plan}"
        );
        run(
            &mut ws,
            &s,
            "project.task.move",
            &[("task", &a), ("status", "Done")],
        )
        .unwrap();
        let board = run(&mut ws, &s, "project.board", &[("project", "Launch")]).unwrap();
        assert!(board.contains("Done (1)"), "{board}");
        let list = run(&mut ws, &s, "project.list", &[]).unwrap();
        assert!(list.contains("Launch") && list.contains("2 task"), "{list}");
        let prog = run(&mut ws, &s, "project.progress", &[("project", "Launch")]).unwrap();
        assert!(prog.starts_with("Launch:"), "{prog}");
    }

    #[test]
    fn bad_input_is_refused_with_a_reason_and_changes_nothing() {
        let (mut ws, store, s) = setup();
        run(&mut ws, &s, "project.add", &[("name", "Launch")]).unwrap();
        let t = first_id(
            &run(
                &mut ws,
                &s,
                "project.task.add",
                &[("project", "Launch"), ("title", "X")],
            )
            .unwrap(),
        );
        assert!(run(
            &mut ws,
            &s,
            "project.task.move",
            &[("task", &t), ("status", "Nope")]
        )
        .is_err());
        assert!(run(
            &mut ws,
            &s,
            "project.task.add",
            &[("project", "Missing"), ("title", "Y")]
        )
        .is_err());
        assert!(run(
            &mut ws,
            &s,
            "project.task.depend",
            &[("task", &t), ("on", &t)]
        )
        .is_err());
        assert!(run(&mut ws, &s, "project.add", &[("name", "  ")]).is_err());
        assert!(run(&mut ws, &s, "project.add", &[("name", &"x".repeat(300))]).is_err());
        assert_eq!(store.borrow().tasks.len(), 1);
        assert_eq!(store.borrow().projects.len(), 1);
    }

    #[test]
    fn a_cycle_is_refused_and_a_viewer_cannot_write() {
        let (mut ws, _store, s) = setup();
        run(&mut ws, &s, "project.add", &[("name", "P")]).unwrap();
        let a = first_id(
            &run(
                &mut ws,
                &s,
                "project.task.add",
                &[("project", "P"), ("title", "A")],
            )
            .unwrap(),
        );
        let b = first_id(
            &run(
                &mut ws,
                &s,
                "project.task.add",
                &[("project", "P"), ("title", "B")],
            )
            .unwrap(),
        );
        run(
            &mut ws,
            &s,
            "project.task.depend",
            &[("task", &b), ("on", &a)],
        )
        .unwrap();
        assert!(
            run(
                &mut ws,
                &s,
                "project.task.depend",
                &[("task", &a), ("on", &b)]
            )
            .is_err(),
            "cycle"
        );
        let v = ws.open_session("acme", "vic", "viewer").unwrap();
        assert!(run(&mut ws, &v, "project.add", &[("name", "Q")]).is_err());
        assert!(run(&mut ws, &v, "project.board", &[("project", "P")]).is_ok());
    }

    #[test]
    fn columns_are_the_kanban_columns() {
        assert_eq!(columns().first(), Some(&"Backlog"));
        assert_eq!(columns().last(), Some(&"Done"));
    }
}
