/** @type {import('next').NextConfig} */
const nextConfig = {
  output: 'standalone',   // needed for Docker multi-stage build
}
export default nextConfig
