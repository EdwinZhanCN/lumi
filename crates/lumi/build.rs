fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    // lumi is a control client of lumid.
    tonic_prost_build::configure()
        .build_server(false)
        .compile_with_config(
            config,
            &[
                "../../proto/home_native/v2/home_native.proto",
                "../../proto/lumi/control/v2/control.proto",
            ],
            &["../../proto"],
        )?;
    Ok(())
}
