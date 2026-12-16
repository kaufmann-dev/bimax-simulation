use std::process::ExitCode;

fn main() -> ExitCode {
    let (code, output) = jawshift::cli::run_cli(std::env::args_os());
    print!("{output}");
    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(code as u8)
    }
}
