plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.nova.companion"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.nova.companion"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

// No AndroidX / NanoHTTPD / runtime dependencies: the UI is plain
// android.app.Activity + framework widgets and the bridge is a
// hand-rolled ServerSocket bound to 127.0.0.1. Fewer moving parts
// for an app whose whole job is a security boundary.
dependencies {
    testImplementation("junit:junit:4.13.2")
}
