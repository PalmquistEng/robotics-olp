$input v_normal, v_instanceData, v_worldPos

#include <bgfx_shader.sh>

void main()
{
	vec3 N = normalize(v_normal);
	float depth = length(u_invView[3].xyz - v_worldPos);
	gl_FragColor = vec4(N, depth);
}
