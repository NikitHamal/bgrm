// Reference Compose app (NOT yet built/tested on a device - see apps/android/README.md).
plugins {
    id("com.android.application") version "8.7.3"
    id("org.jetbrains.kotlin.android") version "2.0.21"
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21"
}

android {
    namespace = "np.nepmatte"
    compileSdk = 35
    defaultConfig {
        applicationId = "np.nepmatte"
        minSdk = 24            // Android 7.0: covers the long tail of low-end school/parent phones
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }
    buildFeatures { compose = true }
    androidResources { noCompress += "onnx" }   // models are read straight from assets
    buildTypes { release { isMinifyEnabled = true } }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
}
