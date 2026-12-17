//! The project board: a project's tasks listed by kanban column, a line to add the next task,
//! and keys to move a task between columns.

use crate::grid::{theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Cursor, Screen};

/// Longest line the input accepts, in characters.
const MAX_INPUT: usize = 200;

/// The kanban columns, left to right (the same names the Project application uses).
pub const COLUMNS: [&str; 5] = ["Backlog", "Todo", "In Progress", "Review", "Done"];

/// A project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRow {
    /// Its id.
    pub id: String,
    /// Its name.
    pub name: String,
}

/// A task of the project being shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskRow {
    /// Its id.
    pub id: String,
    /// Its title.
    pub title: String,
    /// The column it is in.
    pub status: String,
    /// On the critical path.
    pub critical: bool,
}

/// The project screen.
#[derive(Debug, Clone, Default)]
pub struct ProjectScreen {
    /// All projects.
    pub projects: Vec<ProjectRow>,
    /// Which project is shown.
    pub project: usize,
    /// The tasks of the shown project, in any order.
    pub tasks: Vec<TaskRow>,
    cursor: Cursor,
    input: String,
    /// A message for the person.
    pub message: String,
}

impl ProjectScreen {
    /// The id of the project being shown.
    #[must_use]
    pub fn project_id(&self) -> Option<&str> {
        self.projects.get(self.project).map(|p| p.id.as_str())
    }

    /// The tasks in the order they are drawn: column by column.
    fn ordered(&self) -> Vec<&TaskRow> {
        let mut out = Vec::new();
        for col in COLUMNS {
            out.extend(self.tasks.iter().filter(|t| {
                t.status == col || (col == COLUMNS[0] && !COLUMNS.contains(&t.status.as_str()))
            }));
        }
        out
    }

    /// Keeps the cursor inside the list after it changed.
    pub fn refreshed(&mut self) {
        self.project = self.project.min(self.projects.len().saturating_sub(1));
        let n = self.tasks.len();
        self.cursor.clamp(n);
    }

    fn selected_task(&self) -> Option<&TaskRow> {
        self.ordered().get(self.cursor.selected).copied()
    }

    fn shift(&mut self, delta: isize) -> Action {
        let Some(t) = self.selected_task() else {
            return Action::None;
        };
        let at = COLUMNS.iter().position(|c| *c == t.status).unwrap_or(0) as isize;
        let to = at + delta;
        if to < 0 || to >= COLUMNS.len() as isize {
            return Action::None;
        }
        Action::Call {
            capability: "project.task.move".into(),
            args: vec![
                ("task".into(), t.id.clone()),
                ("status".into(), COLUMNS[to as usize].into()),
            ],
        }
    }
}

impl Screen for ProjectScreen {
    fn on_key(&mut self, key: Key) -> Action {
        let len = self.tasks.len();
        match key {
            Key::Char(c) if !c.is_control() => {
                if self.input.chars().count() < MAX_INPUT {
                    self.input.push(c);
                }
                self.message.clear();
            }
            Key::Backspace => {
                self.input.pop();
            }
            Key::Esc => self.input.clear(),
            Key::Up => self.cursor.step(-1, len),
            Key::Down => self.cursor.step(1, len),
            Key::Left if self.input.is_empty() => return self.shift(-1),
            Key::Right if self.input.is_empty() => return self.shift(1),
            Key::PageUp if self.project > 0 => {
                self.project -= 1;
                self.cursor = Cursor::default();
                self.tasks.clear();
            }
            Key::PageDown if self.project + 1 < self.projects.len() => {
                self.project += 1;
                self.cursor = Cursor::default();
                self.tasks.clear();
            }
            Key::Enter => {
                let line = self.input.trim().to_string();
                if line.is_empty() {
                    return Action::None;
                }
                self.input.clear();
                // "+ name" makes a project; anything else is a task of the shown project.
                if let Some(name) = line.strip_prefix("+ ") {
                    return Action::Call {
                        capability: "project.add".into(),
                        args: vec![("name".into(), name.trim().to_string())],
                    };
                }
                return match self.project_id() {
                    Some(id) => Action::Call {
                        capability: "project.task.add".into(),
                        args: vec![("project".into(), id.to_string()), ("title".into(), line)],
                    },
                    None => {
                        self.message = "No project yet. Type \"+ name\" to start one.".into();
                        Action::None
                    }
                };
            }
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        let name = self
            .projects
            .get(self.project)
            .map_or("", |p| p.name.as_str());
        let title = if self.projects.is_empty() {
            "Project".to_string()
        } else {
            format!(
                "Project: {name}  ({}/{})",
                self.project + 1,
                self.projects.len()
            )
        };
        g.boxed(area, Some(&title), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 24 || inner.h < 7 {
            return;
        }
        let list_h = inner.h.saturating_sub(4);
        if self.projects.is_empty() {
            g.text(
                inner.x + 2,
                inner.y + 1,
                "No projects. Type \"+ name\" below to start one.",
                theme::dim(),
                theme::bg(),
            );
        } else if self.tasks.is_empty() {
            g.text(
                inner.x + 2,
                inner.y + 1,
                "No tasks. Type a title below to add one.",
                theme::dim(),
                theme::bg(),
            );
        }
        // Column headings and tasks as one list of rows, headings before their tasks.
        let ordered = self.ordered();
        let mut lines: Vec<(Option<usize>, String)> = Vec::new();
        let mut idx = 0;
        for col in COLUMNS {
            let in_col: Vec<&&TaskRow> = ordered
                .iter()
                .filter(|t| {
                    t.status == col || (col == COLUMNS[0] && !COLUMNS.contains(&t.status.as_str()))
                })
                .collect();
            if in_col.is_empty() {
                continue;
            }
            lines.push((None, format!("{col} ({})", in_col.len())));
            for t in in_col {
                let mark = if t.critical { "*" } else { " " };
                lines.push((Some(idx), format!("{mark} {}", t.title)));
                idx += 1;
            }
        }
        let sel_line = lines
            .iter()
            .position(|(i, _)| *i == Some(self.cursor.selected))
            .unwrap_or(0);
        let top = if sel_line >= list_h {
            sel_line + 1 - list_h
        } else {
            0
        };
        for (n, (task, text)) in lines.iter().skip(top).take(list_h).enumerate() {
            let y = inner.y + 2 + n;
            if y >= inner.y + inner.h - 2 {
                break;
            }
            match task {
                None => {
                    g.text_fit(
                        inner.x + 1,
                        y,
                        inner.w - 2,
                        text,
                        theme::accent(),
                        theme::bg(),
                    );
                }
                Some(i) => {
                    let sel = *i == self.cursor.selected;
                    let bg = if sel { theme::select() } else { theme::bg() };
                    g.fill(Rect::new(inner.x, y, inner.w, 1), bg);
                    g.text_fit(inner.x + 3, y, inner.w - 4, text, theme::text(), bg);
                }
            }
        }
        let foot = inner.y + inner.h;
        if !self.message.is_empty() {
            g.text_fit(
                inner.x + 1,
                foot - 2,
                inner.w - 2,
                &self.message,
                theme::warn(),
                theme::bg(),
            );
        }
        g.text_fit(
            inner.x + 1,
            foot - 1,
            inner.w - 2,
            &format!("Add: {}_", self.input),
            theme::text(),
            theme::bg(),
        );
    }

    fn hints(&self) -> String {
        "type + Enter add task  \"+ name\" new project  Up/Down choose  Left/Right move  PgUp/PgDn project"
            .into()
    }

    fn copy_text(&self) -> Option<String> {
        if self.input.is_empty() {
            self.selected_task().map(|t| t.title.clone())
        } else {
            Some(self.input.clone())
        }
    }

    fn paste_text(&mut self, text: &str) {
        for c in text.chars().filter(|c| !c.is_control()) {
            if self.input.chars().count() < MAX_INPUT {
                self.input.push(c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(id: &str, title: &str, status: &str) -> TaskRow {
        TaskRow {
            id: id.into(),
            title: title.into(),
            status: status.into(),
            critical: false,
        }
    }

    fn screen() -> ProjectScreen {
        ProjectScreen {
            projects: vec![
                ProjectRow {
                    id: "p1".into(),
                    name: "Launch".into(),
                },
                ProjectRow {
                    id: "p2".into(),
                    name: "Other".into(),
                },
            ],
            tasks: vec![
                task("t1", "Design", "Done"),
                task("t2", "Build", "In Progress"),
                task("t3", "Plan", "Backlog"),
            ],
            ..ProjectScreen::default()
        }
    }

    fn drawn(s: &ProjectScreen, w: usize, h: usize) -> String {
        let mut g = Grid::new(w, h);
        let a = g.area();
        s.draw(&mut g, a);
        g.to_text()
    }

    fn type_line(s: &mut ProjectScreen, line: &str) -> Action {
        for c in line.chars() {
            s.on_key(Key::Char(c));
        }
        s.on_key(Key::Enter)
    }

    #[test]
    fn tasks_are_listed_under_their_column_in_order() {
        let t = drawn(&screen(), 60, 16);
        assert!(t.contains("Project: Launch  (1/2)"), "{t}");
        let (b, i, d) = (
            t.find("Backlog (1)").unwrap(),
            t.find("In Progress (1)").unwrap(),
            t.find("Done (1)").unwrap(),
        );
        assert!(b < i && i < d, "{t}");
        assert!(t.contains("Design") && t.contains("Build") && t.contains("Plan"));
    }

    #[test]
    fn typing_adds_a_task_to_the_shown_project_and_plus_makes_a_project() {
        let mut s = screen();
        assert_eq!(
            type_line(&mut s, "  Write copy "),
            Action::Call {
                capability: "project.task.add".into(),
                args: vec![
                    ("project".into(), "p1".into()),
                    ("title".into(), "Write copy".into())
                ]
            }
        );
        assert_eq!(
            type_line(&mut s, "+ Roadmap"),
            Action::Call {
                capability: "project.add".into(),
                args: vec![("name".into(), "Roadmap".into())]
            }
        );
        assert_eq!(type_line(&mut s, "   "), Action::None);
    }

    #[test]
    fn with_no_project_a_task_cannot_be_added_and_the_screen_says_why() {
        let mut s = ProjectScreen::default();
        assert_eq!(type_line(&mut s, "x"), Action::None);
        assert!(s.message.contains("No project yet"));
        assert!(drawn(&s, 60, 14).contains("No projects"));
    }

    #[test]
    fn left_and_right_move_the_chosen_task_between_columns() {
        let mut s = screen();
        // Drawn order: Plan (Backlog), Build (In Progress), Design (Done).
        s.on_key(Key::Down);
        assert_eq!(
            s.on_key(Key::Right),
            Action::Call {
                capability: "project.task.move".into(),
                args: vec![
                    ("task".into(), "t2".into()),
                    ("status".into(), "Review".into())
                ]
            }
        );
        assert_eq!(
            s.on_key(Key::Left),
            Action::Call {
                capability: "project.task.move".into(),
                args: vec![
                    ("task".into(), "t2".into()),
                    ("status".into(), "Todo".into())
                ]
            }
        );
        // The ends of the board do nothing; so do Left/Right while typing.
        s.on_key(Key::Up);
        assert_eq!(
            s.on_key(Key::Left),
            Action::None,
            "Backlog is the first column"
        );
        s.on_key(Key::Down);
        s.on_key(Key::Down);
        assert_eq!(
            s.on_key(Key::Right),
            Action::None,
            "Done is the last column"
        );
        s.on_key(Key::Char('a'));
        assert_eq!(s.on_key(Key::Left), Action::None);
    }

    #[test]
    fn page_keys_change_project_and_clear_the_old_tasks() {
        let mut s = screen();
        s.on_key(Key::PageDown);
        assert_eq!(s.project_id(), Some("p2"));
        assert!(s.tasks.is_empty());
        s.on_key(Key::PageDown);
        assert_eq!(s.project_id(), Some("p2"), "no further");
        s.on_key(Key::PageUp);
        assert_eq!(s.project_id(), Some("p1"));
    }

    #[test]
    fn copy_gives_the_input_or_the_chosen_title() {
        let mut s = screen();
        assert_eq!(s.copy_text().as_deref(), Some("Plan"));
        s.paste_text("hello\nthere");
        assert_eq!(s.copy_text().as_deref(), Some("hellothere"));
    }

    #[test]
    fn drawing_never_panics_at_any_size_and_with_many_tasks() {
        let mut s = screen();
        s.tasks = (0..200)
            .map(|i| task(&format!("t{i}"), &"word ".repeat(30), COLUMNS[i % 5]))
            .collect();
        for _ in 0..150 {
            s.on_key(Key::Down);
        }
        for w in 0..70 {
            for h in 0..24 {
                drawn(&s, w, h);
            }
        }
        s.tasks.push(task("odd", "unknown status", "???"));
        s.refreshed();
        drawn(&s, 60, 20);
    }
}
