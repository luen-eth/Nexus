fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=assets/nexus.ico");
        println!("cargo:rerun-if-changed=packaging/windows/nexus.rc");
        embed_resource::compile_for(
            "packaging/windows/nexus.rc",
            ["nexus"],
            embed_resource::NONE,
        )
        .manifest_required()
        .expect("Failed to compile the Nexus icon. Install Windows SDK resource tools.");
    }
}
