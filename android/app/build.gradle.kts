plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "app.airswipe"
    compileSdk = 35

    defaultConfig {
        applicationId = "app.airswipe"
        minSdk = 26
        targetSdk = 35
        // CI passes the run number, so every build is a valid *upgrade* of the previous one
        // (installing a lower versionCode over a higher one is a classic "App not installed").
        versionCode = System.getenv("AIRSWIPE_VERSION_CODE")?.toIntOrNull() ?: 1
        versionName = "0.2.0"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }   // phones only: smaller, faster to install
    }

    // Release signing: values come from the environment only. Nothing is hardcoded or committed.
    // See docs/INSTALLATION.md ("Signing a release build").
    val keystorePath: String? = System.getenv("AIRSWIPE_KEYSTORE_FILE")
    signingConfigs {
        // A committed, fixed *test* key: every CI build has the same signature, so a new APK installs over
        // the old one. (Without this each CI run signs with a fresh random key => "App not installed".)
        getByName("debug") {
            storeFile = file("debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
        if (keystorePath != null) {
            create("release") {
                storeFile = file(keystorePath)
                storePassword = System.getenv("AIRSWIPE_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("AIRSWIPE_KEY_ALIAS")
                keyPassword = System.getenv("AIRSWIPE_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            // Minification is off on purpose: MediaPipe needs hand-tuned keep rules that have not
            // been verified on a device yet (see proguard-rules.pro).
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (keystorePath != null) signingConfig = signingConfigs.getByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { viewBinding = true }

    // The MediaPipe model must be stored uncompressed in the APK.
    androidResources { noCompress += "task" }

    sourceSets {
        getByName("main").java.srcDirs("src/main/kotlin")
        getByName("test").java.srcDirs("src/test/kotlin")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-service:2.8.7")
    implementation("androidx.lifecycle:lifecycle-livedata-ktx:2.8.7")

    val camerax = "1.3.4"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")

    implementation("com.google.mediapipe:tasks-vision:0.10.14")

    testImplementation("junit:junit:4.13.2")
}
